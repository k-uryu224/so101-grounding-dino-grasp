#!/usr/bin/env python

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from lerobot.research.visual_prompt import VisualAnnotation


Position = tuple[int, int]


@dataclass(frozen=True)
class GridRenderState:
    width: int
    height: int
    current_position: Position
    target_position: Position
    obstacle_positions: tuple[Position, ...]
    map_id: str = "grid"


class GridRenderer:
    def __init__(self, background_color: str = "white") -> None:
        self.background_color = background_color

    def render(
        self,
        grid_state: GridRenderState,
        out_path: str,
        annotations: list["VisualAnnotation"] | None = None,
        cell_size: int = 128,
    ) -> str:
        try:
            from PIL import Image, ImageDraw, ImageFont
        except ImportError as exc:
            raise RuntimeError(
                "Pillow is required for grid rendering. Install Pillow or skip image-based experiments."
            ) from exc

        image = Image.new(
            "RGB",
            (grid_state.width * cell_size, grid_state.height * cell_size),
            self.background_color,
        )
        draw = ImageDraw.Draw(image, "RGBA")
        font = ImageFont.load_default()

        for y in range(grid_state.height):
            for x in range(grid_state.width):
                box = self._cell_box(grid_state, (x, y), cell_size)
                draw.rectangle(box, outline=(210, 214, 220), width=2)

        for obstacle in grid_state.obstacle_positions:
            box = self._cell_box(grid_state, obstacle, cell_size)
            draw.rounded_rectangle(
                self._inset_box(box, cell_size * 0.16),
                radius=int(cell_size * 0.09),
                fill=(255, 235, 235),
                outline=(214, 64, 69),
                width=max(3, cell_size // 18),
            )

        target_box = self._cell_box(grid_state, grid_state.target_position, cell_size)
        draw.ellipse(
            self._inset_box(target_box, cell_size * 0.22),
            fill=(221, 250, 223),
            outline=(33, 145, 80),
            width=max(3, cell_size // 18),
        )

        robot_box = self._cell_box(grid_state, grid_state.current_position, cell_size)
        draw.ellipse(
            self._inset_box(robot_box, cell_size * 0.27),
            fill=(223, 236, 255),
            outline=(40, 96, 196),
            width=max(3, cell_size // 18),
        )

        for annotation in annotations or []:
            self._draw_annotation(draw, grid_state, annotation, cell_size, font)

        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path)
        return str(path)

    def _draw_annotation(
        self,
        draw,
        grid_state: GridRenderState,
        annotation: "VisualAnnotation",
        cell_size: int,
        font,
    ) -> None:
        position = annotation.position
        if position is None and annotation.direction:
            position = self._direction_to_position(
                grid_state.current_position,
                annotation.direction,
                grid_state,
            )

        if annotation.type == "target_box":
            target = position or grid_state.target_position
            box = self._cell_box(grid_state, target, cell_size)
            draw.rounded_rectangle(
                self._inset_box(box, cell_size * 0.08),
                radius=int(cell_size * 0.08),
                outline=self._resolve_color(annotation.color, (33, 145, 80)),
                width=max(5, cell_size // 14),
            )
            return

        if annotation.type == "obstacle_box" and position is not None:
            box = self._cell_box(grid_state, position, cell_size)
            draw.rounded_rectangle(
                self._inset_box(box, cell_size * 0.08),
                radius=int(cell_size * 0.08),
                outline=self._resolve_color(annotation.color, (214, 64, 69)),
                width=max(5, cell_size // 14),
            )
            return

        if annotation.type == "attention_circle":
            focus = position or grid_state.current_position
            box = self._cell_box(grid_state, focus, cell_size)
            draw.ellipse(
                self._inset_box(box, cell_size * 0.02),
                outline=self._resolve_color(annotation.color, (120, 120, 120, 150)),
                width=max(4, cell_size // 16),
            )
            return

        if annotation.type == "risk_cross" and position is not None:
            box = self._inset_box(self._cell_box(grid_state, position, cell_size), cell_size * 0.2)
            color = self._resolve_color(annotation.color, (214, 64, 69))
            draw.line((box[0], box[1], box[2], box[3]), fill=color, width=max(6, cell_size // 16))
            draw.line((box[0], box[3], box[2], box[1]), fill=color, width=max(6, cell_size // 16))
            return

        if annotation.type == "promising_arrow" and (annotation.direction or position is not None):
            start = self._cell_center(grid_state, grid_state.current_position, cell_size)
            end_position = position if position is not None else self._direction_to_position(grid_state.current_position, annotation.direction or "forward", grid_state)
            end = self._cell_center(grid_state, end_position, cell_size)
            color = self._resolve_color(annotation.color, (55, 116, 224))
            draw.line((start[0], start[1], end[0], end[1]), fill=color, width=max(6, cell_size // 16))
            head = max(10, cell_size // 7)
            dx = end[0] - start[0]
            dy = end[1] - start[1]
            if dx > 0:
                points = [(end[0], end[1]), (end[0] - head, end[1] - head // 2), (end[0] - head, end[1] + head // 2)]
            elif dx < 0:
                points = [(end[0], end[1]), (end[0] + head, end[1] - head // 2), (end[0] + head, end[1] + head // 2)]
            elif dy < 0:
                points = [(end[0], end[1]), (end[0] - head // 2, end[1] + head), (end[0] + head // 2, end[1] + head)]
            else:
                points = [(end[0], end[1]), (end[0] - head // 2, end[1] - head), (end[0] + head // 2, end[1] - head)]
            draw.polygon(points, fill=color)
            return

        if annotation.type == "route_polyline" and annotation.cells:
            color = self._resolve_color(annotation.color, (55, 116, 224))
            points = [self._cell_center(grid_state, cell, cell_size) for cell in annotation.cells]
            if len(points) >= 2:
                draw.line(points, fill=color, width=max(5, cell_size // 18))
            for point in points:
                radius = max(3, cell_size // 22)
                draw.ellipse((point[0] - radius, point[1] - radius, point[0] + radius, point[1] + radius), fill=color)
            return

        if annotation.type == "route_label" and position is not None:
            center = self._offset_point(self._cell_center(grid_state, position, cell_size), annotation.offset)
            radius = max(11, cell_size // 8)
            fill = self._resolve_color(annotation.color, (55, 116, 224))
            draw.ellipse((center[0] - radius, center[1] - radius, center[0] + radius, center[1] + radius), fill=fill, outline=(255, 255, 255), width=max(2, cell_size // 32))
            if annotation.label:
                text_box = draw.textbbox((0, 0), annotation.label, font=font)
                text_w = text_box[2] - text_box[0]
                text_h = text_box[3] - text_box[1]
                draw.text((center[0] - text_w / 2, center[1] - text_h / 2 - 1), annotation.label, fill=(255, 255, 255), font=font)
            return

        if annotation.type in {"route_symbol", "point_symbol"} and position is not None:
            center = self._offset_point(self._cell_center(grid_state, position, cell_size), annotation.offset)
            self._draw_icon(draw, center, annotation.icon or "risk", self._resolve_color(annotation.color, (214, 64, 69)), cell_size)
            return

        if annotation.type == "legend":
            self._draw_legend(draw, grid_state, cell_size, font)
            return

        if annotation.type == "trajectory_line" and position is not None:
            start = self._cell_center(grid_state, grid_state.current_position, cell_size)
            end = self._cell_center(grid_state, position, cell_size)
            draw.line(
                (start[0], start[1], end[0], end[1]),
                fill=self._resolve_color(annotation.color, (124, 92, 245)),
                width=max(4, cell_size // 20),
            )

    def _draw_icon(self, draw, center: tuple[int, int], icon: str, color, cell_size: int) -> None:
        half = max(9, cell_size // 9)
        cx, cy = center
        if icon == "fail":
            draw.line((cx - half, cy - half, cx + half, cy + half), fill=color, width=max(4, cell_size // 24))
            draw.line((cx - half, cy + half, cx + half, cy - half), fill=color, width=max(4, cell_size // 24))
            return
        if icon == "success":
            points = [(cx - half, cy), (cx - half // 3, cy + half), (cx + half, cy - half)]
            draw.line(points, fill=color, width=max(4, cell_size // 24), joint="curve")
            return
        if icon == "risk":
            draw.polygon([(cx, cy - half), (cx - half, cy + half), (cx + half, cy + half)], outline=color, fill=None, width=max(3, cell_size // 28))
            draw.line((cx, cy - half // 3, cx, cy + half // 3), fill=color, width=max(3, cell_size // 28))
            draw.ellipse((cx - 2, cy + half // 2 - 2, cx + 2, cy + half // 2 + 2), fill=color)
            return
        if icon == "loop":
            draw.arc((cx - half, cy - half, cx + half, cy + half), start=45, end=320, fill=color, width=max(3, cell_size // 28))
            draw.polygon([(cx + half - 2, cy - 2), (cx + half + 6, cy - 10), (cx + half + 4, cy + 2)], fill=color)
            return
        if icon == "timeout":
            draw.polygon([(cx - half // 2, cy - half), (cx + half // 2, cy - half), (cx - half // 2, cy), (cx + half // 2, cy)], outline=color, width=max(3, cell_size // 28))
            draw.polygon([(cx - half // 2, cy), (cx + half // 2, cy), (cx - half // 2, cy + half), (cx + half // 2, cy + half)], outline=color, width=max(3, cell_size // 28))
            return
        draw.ellipse((cx - half, cy - half, cx + half, cy + half), outline=color, width=max(3, cell_size // 28))

    def _draw_legend(self, draw, grid_state: GridRenderState, cell_size: int, font) -> None:
        width = grid_state.width * cell_size
        height = grid_state.height * cell_size
        box_width = min(width - 12, max(150, cell_size * 3))
        box_height = max(26, cell_size // 2)
        left = width - box_width - 8
        top = height - box_height - 8
        draw.rounded_rectangle((left, top, left + box_width, top + box_height), radius=8, fill=(255, 255, 255, 220), outline=(190, 190, 190), width=1)
        legend_items = [("fail", "X"), ("success", "ok"), ("risk", "!"), ("loop", "loop"), ("timeout", "time")]
        cursor_x = left + 10
        baseline_y = top + box_height // 2
        for icon, text in legend_items:
            self._draw_icon(draw, (cursor_x + 8, baseline_y), icon, self._resolve_color(self._color_name_for_icon(icon), (55, 116, 224)), cell_size // 2)
            cursor_x += 18
            draw.text((cursor_x, baseline_y - 7), text, fill=(60, 60, 60), font=font)
            cursor_x += max(18, len(text) * 7)

    def _cell_box(self, grid_state: GridRenderState, position: Position, cell_size: int) -> tuple[int, int, int, int]:
        x, y = position
        top = (grid_state.height - 1 - y) * cell_size
        left = x * cell_size
        return (left, top, left + cell_size, top + cell_size)

    def _cell_center(self, grid_state: GridRenderState, position: Position, cell_size: int) -> tuple[int, int]:
        box = self._cell_box(grid_state, position, cell_size)
        return ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2)

    def _direction_to_position(
        self,
        current_position: Position,
        direction: str,
        grid_state: GridRenderState,
    ) -> Position:
        offsets = {"left": (-1, 0), "right": (1, 0), "forward": (0, 1), "back": (0, -1)}
        dx, dy = offsets.get(direction, (0, 0))
        candidate = (current_position[0] + dx, current_position[1] + dy)
        x = min(max(candidate[0], 0), grid_state.width - 1)
        y = min(max(candidate[1], 0), grid_state.height - 1)
        return (x, y)

    def _inset_box(self, box: tuple[int, int, int, int], inset: float) -> tuple[int, int, int, int]:
        inset_int = int(inset)
        return (box[0] + inset_int, box[1] + inset_int, box[2] - inset_int, box[3] - inset_int)

    def _offset_point(self, point: tuple[int, int], offset: tuple[int, int] | None) -> tuple[int, int]:
        if offset is None:
            return point
        return (point[0] + offset[0], point[1] + offset[1])

    def _resolve_color(self, color: str | None, default):
        if color is None:
            return default
        named = {
            "red": (214, 64, 69),
            "green": (33, 145, 80),
            "blue": (55, 116, 224),
            "gray": (120, 120, 120),
            "yellow": (224, 177, 30),
        }
        return named.get(color.lower(), default)

    def _color_name_for_icon(self, icon: str) -> str:
        return {
            "fail": "red",
            "success": "green",
            "risk": "yellow",
            "loop": "yellow",
            "timeout": "yellow",
        }.get(icon, "blue")
