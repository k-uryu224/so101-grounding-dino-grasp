#!/usr/bin/env python

from __future__ import annotations

import csv
from argparse import Namespace
from pathlib import Path

from PIL import Image

from lerobot.research.object_memory import load_object_memory
from lerobot.research.robot_real import run_robot_vlm_demo
from lerobot.research.task_points import (
    build_task_points_config,
    load_task_points_config,
    save_task_points_config,
)


def _make_scene(path: Path, *, occluded: bool) -> None:
    image = Image.new("RGB", (640, 480), color=(236, 239, 241))
    for x in range(80, 560):
        for y in range(360, 430):
            image.putpixel((x, y), (214, 205, 190))
    if not occluded:
        for dx in range(-24, 25):
            for dy in range(-6, 7):
                image.putpixel((282 + dx, 230 + dy), (35, 95, 210))
    else:
        for dx in range(-90, 91):
            for dy in range(-36, 37):
                image.putpixel((300 + dx, 240 + dy), (200, 214, 220))
    image.save(path)


def _args(tmp_path: Path, **overrides) -> Namespace:
    base = dict(
        model="gemma4:latest",
        task_instruction="ペンを掴め",
        condition="memory_guided_route_candidates",
        selection_mode="route",
        robot_backend="dryrun",
        camera_backend="dummy",
        camera_index=1,
        camera_role="overhead",
        camera_config=str(tmp_path / "camera_config.json"),
        observation_source="image_file",
        input_image="",
        task_points_config="",
        target_x=None,
        target_y=None,
        target_norm_x=None,
        target_norm_y=None,
        route_start_norm_x=0.50,
        route_start_norm_y=0.88,
        memory_presentation="none",
        memory_marker_type="point",
        candidate_goal_mode="memory_target",
        use_object_memory="false",
        update_object_memory="false",
        dry_run_vlm="false",
        object_memory_path=str(tmp_path / "object_memory.jsonl"),
        object_memory_confidence=1.0,
        object_memory_note="",
        visibility_state="visible",
        occluder_type="unknown",
        enable_robot=False,
        robot_port=None,
        robot_id="so101_route_demo",
        robot_type="so101_follower",
        speed="low",
        max_actions=1,
        max_route_actions=5,
        forced_action="",
        forced_route="B",
        require_confirmation="false",
        require_calibration="false",
        calibration_csv=str(tmp_path / "calibration.csv"),
        ask_operator_feedback="false",
        scenario="memory_detour_5x5",
        ollama_endpoint="http://example.invalid/api/chat",
        json_mode="true",
        min_confidence=0.0,
        out_dir=tmp_path / "robot_demo",
    )
    base.update(overrides)
    return Namespace(**base)


def test_task_points_config_can_be_saved_and_loaded(tmp_path: Path):
    config = build_task_points_config(
        camera_role="overhead",
        task_instruction="ペンを掴め",
        image_size=(640, 480),
        route_start_xy=(120, 400),
        target_xy=(280, 230),
        obstacle_xys=[(330, 220), (360, 230)],
    )
    path = save_task_points_config(tmp_path / "pen_points.json", config)
    loaded = load_task_points_config(path)
    assert loaded.target_object == "pen"
    assert loaded.route_start is not None and loaded.route_start.x == 120
    assert loaded.target is not None and loaded.target.y == 230
    assert len(loaded.obstacles) == 2


def test_run_robot_vlm_demo_uses_task_points_config_for_visible_target(tmp_path: Path):
    visible_image = tmp_path / "pen_visible.png"
    _make_scene(visible_image, occluded=False)
    points_path = save_task_points_config(
        tmp_path / "pen_points.json",
        build_task_points_config(
            camera_role="overhead",
            task_instruction="ペンを掴め",
            image_size=(640, 480),
            route_start_xy=(150, 410),
            target_xy=(282, 230),
            obstacle_xys=[(330, 220)],
        ),
    )
    memory_path = tmp_path / "object_memory.jsonl"
    csv_path = run_robot_vlm_demo(
        _args(
            tmp_path,
            input_image=str(visible_image),
            task_points_config=str(points_path),
            update_object_memory="true",
            object_memory_path=str(memory_path),
        )
    )
    row = next(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    assert row["target_source"] == "visible_target"
    assert row["target_object"] == "pen"
    assert row["route_start_x"] == "150"
    assert row["route_start_y"] == "410"
    memories = load_object_memory(memory_path)
    assert memories and memories[-1].object_name == "pen"


def test_run_robot_vlm_demo_prefers_object_memory_over_task_points_target_when_requested(tmp_path: Path):
    visible_image = tmp_path / "pen_visible.png"
    occluded_image = tmp_path / "pen_occluded.png"
    _make_scene(visible_image, occluded=False)
    _make_scene(occluded_image, occluded=True)
    points_path = save_task_points_config(
        tmp_path / "pen_points.json",
        build_task_points_config(
            camera_role="overhead",
            task_instruction="ペンを掴め",
            image_size=(640, 480),
            route_start_xy=(150, 410),
            target_xy=(282, 230),
        ),
    )
    memory_path = tmp_path / "object_memory.jsonl"
    run_robot_vlm_demo(
        _args(
            tmp_path,
            input_image=str(visible_image),
            task_points_config=str(points_path),
            update_object_memory="true",
            object_memory_path=str(memory_path),
            out_dir=tmp_path / "visible_demo",
        )
    )
    csv_path = run_robot_vlm_demo(
        _args(
            tmp_path,
            input_image=str(occluded_image),
            task_points_config=str(points_path),
            use_object_memory="true",
            memory_presentation="visual",
            memory_marker_type="uncertainty",
            object_memory_path=str(memory_path),
            visibility_state="occluded",
            out_dir=tmp_path / "occluded_demo",
        )
    )
    row = next(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    assert row["target_source"] == "object_memory"
    assert row["object_memory_used"] in {"True", "true", "1"}
    assert "memory_marker_uncertainty" in row["annotation_types"]
    assert row["route_start_x"] == "150"
    assert row["route_start_y"] == "410"
