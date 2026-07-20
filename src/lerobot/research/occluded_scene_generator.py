#!/usr/bin/env python

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw

from lerobot.research.task_points import TaskPointsConfig, load_task_points_config


DEVELOPMENT_NOTE = (
    "Derived occluded scene for camera-unavailable development and evaluation. "
    "This is not final fresh-capture experiment data."
)


def _load_points(points: str | Path | TaskPointsConfig) -> TaskPointsConfig:
    if isinstance(points, TaskPointsConfig):
        return points
    return load_task_points_config(points)


def _target_center(points: TaskPointsConfig) -> tuple[int, int]:
    if points.target is None:
        raise ValueError("task-points-config must include a target point to derive an occluded scene")
    return points.target.x, points.target.y


def _draw_box_occluder(draw: ImageDraw.ImageDraw, center: tuple[int, int], image_size: tuple[int, int]) -> None:
    width, height = image_size
    cx, cy = center
    box_w = max(72, width // 7)
    box_h = max(42, height // 9)
    left = cx - box_w // 2
    top = cy - box_h // 2
    right = cx + box_w // 2
    bottom = cy + box_h // 2
    draw.rounded_rectangle((left, top, right, bottom), radius=10, fill=(197, 54, 63), outline=(128, 24, 31), width=3)
    draw.line((left + 12, top + 10, right - 12, top + 10), fill=(238, 180, 184), width=2)


def _draw_cloth_occluder(base: Image.Image, center: tuple[int, int], image_size: tuple[int, int]) -> None:
    width, height = image_size
    cx, cy = center
    overlay = Image.new("RGBA", base.size, (255, 255, 255, 0))
    draw = ImageDraw.Draw(overlay)
    radius_x = max(88, width // 7)
    radius_y = max(52, height // 10)
    draw.ellipse(
        (cx - radius_x, cy - radius_y, cx + radius_x, cy + radius_y),
        fill=(117, 133, 168, 118),
        outline=(84, 96, 122, 180),
        width=3,
    )
    draw.polygon(
        [
            (cx - radius_x + 18, cy - radius_y // 2),
            (cx - radius_x // 3, cy - radius_y - 12),
            (cx + radius_x // 3, cy - radius_y + 4),
            (cx + radius_x - 18, cy - radius_y // 3),
            (cx + radius_x // 3, cy + radius_y - 6),
            (cx - radius_x // 3, cy + radius_y - 2),
        ],
        fill=(139, 153, 187, 86),
        outline=(84, 96, 122, 150),
    )
    base.alpha_composite(overlay)


def _draw_hand_occluder(base: Image.Image, center: tuple[int, int], image_size: tuple[int, int]) -> None:
    width, height = image_size
    cx, cy = center
    overlay = Image.new("RGBA", base.size, (255, 255, 255, 0))
    draw = ImageDraw.Draw(overlay)
    palm_w = max(86, width // 7)
    palm_h = max(54, height // 10)
    draw.ellipse(
        (cx - palm_w // 2, cy - palm_h // 2, cx + palm_w // 2, cy + palm_h // 2),
        fill=(229, 190, 162, 205),
        outline=(170, 134, 109, 220),
        width=3,
    )
    finger_w = max(12, width // 40)
    finger_h = max(30, height // 12)
    for offset in (-24, -8, 8, 24):
        draw.rounded_rectangle(
            (cx + offset - finger_w // 2, cy - palm_h // 2 - finger_h + 10, cx + offset + finger_w // 2, cy - palm_h // 2 + 16),
            radius=6,
            fill=(229, 190, 162, 205),
            outline=(170, 134, 109, 220),
            width=2,
        )
    base.alpha_composite(overlay)


def generate_occluded_scene(
    *,
    input_image: str | Path,
    task_points_config: str | Path | TaskPointsConfig,
    occluder_type: str,
    target_object: str,
    out: str | Path,
    metadata_out: str | Path | None = None,
) -> tuple[Path, Path]:
    input_path = Path(input_image)
    if not input_path.exists():
        raise FileNotFoundError(f"Input image was not found: {input_path}")
    points = _load_points(task_points_config)
    center = _target_center(points)
    output_path = Path(out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = Path(metadata_out) if metadata_out else output_path.with_suffix(".json")

    image = Image.open(input_path).convert("RGBA")
    image_size = image.size
    occluder_key = occluder_type.strip().lower()
    if occluder_key == "box":
        draw = ImageDraw.Draw(image)
        _draw_box_occluder(draw, center, image_size)
    elif occluder_key == "cloth":
        _draw_cloth_occluder(image, center, image_size)
    elif occluder_key == "hand":
        _draw_hand_occluder(image, center, image_size)
    else:
        draw = ImageDraw.Draw(image)
        radius = max(72, image_size[0] // 8)
        draw.ellipse(
            (center[0] - radius, center[1] - radius // 2, center[0] + radius, center[1] + radius // 2),
            fill=(120, 120, 120, 190),
            outline=(70, 70, 70, 230),
            width=3,
        )

    image.convert("RGB").save(output_path)
    metadata = {
        "derived_from": str(input_path),
        "occluder_type": occluder_key,
        "target_object": target_object,
        "camera_role": points.camera_role,
        "task_instruction": points.task_instruction,
        "target_center": {"x": center[0], "y": center[1]},
        "development_note": DEVELOPMENT_NOTE,
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path, metadata_path


__all__ = ["DEVELOPMENT_NOTE", "generate_occluded_scene"]
