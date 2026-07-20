#!/usr/bin/env python

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from lerobot.research.object_memory import extract_target_object


@dataclass(frozen=True)
class TaskPoint:
    x: int
    y: int
    norm_x: float
    norm_y: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass(frozen=True)
class TaskPointsConfig:
    camera_role: str
    task_instruction: str
    target_object: str
    route_start: TaskPoint | None = None
    target: TaskPoint | None = None
    obstacles: tuple[TaskPoint, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "camera_role": self.camera_role,
            "task_instruction": self.task_instruction,
            "target_object": self.target_object,
            "route_start": self.route_start.to_dict() if self.route_start is not None else None,
            "target": self.target.to_dict() if self.target is not None else None,
            "obstacles": [point.to_dict() for point in self.obstacles],
        }


def build_task_point(x: int, y: int, image_size: tuple[int, int]) -> TaskPoint:
    width, height = image_size
    return TaskPoint(
        x=int(x),
        y=int(y),
        norm_x=float(x) / float(width),
        norm_y=float(y) / float(height),
    )


def build_task_points_config(
    *,
    camera_role: str,
    task_instruction: str,
    image_size: tuple[int, int],
    route_start_xy: tuple[int, int] | None,
    target_xy: tuple[int, int] | None,
    obstacle_xys: list[tuple[int, int]] | None = None,
) -> TaskPointsConfig:
    obstacle_xys = obstacle_xys or []
    return TaskPointsConfig(
        camera_role=camera_role,
        task_instruction=task_instruction,
        target_object=extract_target_object(task_instruction),
        route_start=build_task_point(route_start_xy[0], route_start_xy[1], image_size) if route_start_xy is not None else None,
        target=build_task_point(target_xy[0], target_xy[1], image_size) if target_xy is not None else None,
        obstacles=tuple(build_task_point(x, y, image_size) for x, y in obstacle_xys),
    )


def save_task_points_config(path: str | Path, config: TaskPointsConfig) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(config.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path


def _load_task_point(payload: dict[str, object] | None) -> TaskPoint | None:
    if payload is None:
        return None
    return TaskPoint(
        x=int(payload["x"]),
        y=int(payload["y"]),
        norm_x=float(payload["norm_x"]),
        norm_y=float(payload["norm_y"]),
    )


def load_task_points_config(path: str | Path) -> TaskPointsConfig:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return TaskPointsConfig(
        camera_role=str(payload.get("camera_role", "unknown")),
        task_instruction=str(payload.get("task_instruction", "")),
        target_object=str(payload.get("target_object") or extract_target_object(str(payload.get("task_instruction", "")))),
        route_start=_load_task_point(payload.get("route_start")),
        target=_load_task_point(payload.get("target")),
        obstacles=tuple(_load_task_point(point) for point in payload.get("obstacles", []) if point is not None),
    )
