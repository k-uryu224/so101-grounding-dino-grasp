#!/usr/bin/env python

from __future__ import annotations

import csv
import json
from argparse import Namespace
from pathlib import Path

from PIL import Image

from lerobot.research.hidden_object_memory_experiment import (
    aggregate_hidden_object_results,
    generate_synthetic_hidden_object_scene,
    main_generate_occluded_scene,
    resolve_hidden_object_condition,
    run_hidden_object_memory_experiment,
)
from lerobot.research.occluded_scene_generator import generate_occluded_scene
from lerobot.research.robot_real import build_macro_route_candidates_for_goal
from lerobot.research.task_points import build_task_points_config, save_task_points_config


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


def test_resolve_hidden_object_condition_maps_cli_names():
    assert resolve_hidden_object_condition("none") == ("none", None)
    assert resolve_hidden_object_condition("text") == ("text", None)
    assert resolve_hidden_object_condition("visual_point") == ("visual", "point")
    assert resolve_hidden_object_condition("visual_uncertainty") == ("visual", "uncertainty")
    assert resolve_hidden_object_condition("visual_occlusion") == ("visual", "occlusion")


def test_aggregate_hidden_object_results_summarizes_route_distribution():
    rows = [
        {"condition": "none", "prompt_ablation_mode": "verbose", "selection_mode": "route", "candidate_goal_mode": "fixed", "selected_route_id": "A", "valid_json": True, "route_selection_valid": True, "hidden_action_valid": False, "selected_route_reaches_memory_target": False, "selected_route_is_nearest_to_memory_target": False, "selected_route_intersects_uncertainty_region": False, "selected_route_avoids_occluder_region": False, "vlm_latency_s": 1.0, "parse_error": ""},
        {"condition": "none", "prompt_ablation_mode": "verbose", "selection_mode": "route", "candidate_goal_mode": "fixed", "selected_route_id": "B", "valid_json": False, "route_selection_valid": False, "hidden_action_valid": False, "selected_route_reaches_memory_target": False, "selected_route_is_nearest_to_memory_target": True, "selected_route_intersects_uncertainty_region": False, "selected_route_avoids_occluder_region": False, "vlm_latency_s": 2.0, "parse_error": "bad"},
        {"condition": "visual_point", "prompt_ablation_mode": "minimal", "selection_mode": "hidden_object_action", "candidate_goal_mode": "fixed", "selected_route_id": "B", "valid_json": True, "route_selection_valid": True, "hidden_action_valid": True, "selected_action_type": "approach_memory_target", "selected_target_id": "M", "selected_route_reaches_memory_target": True, "selected_route_is_nearest_to_memory_target": True, "selected_route_intersects_uncertainty_region": True, "selected_route_avoids_occluder_region": True, "vlm_latency_s": 3.0, "parse_error": ""},
    ]
    summaries = aggregate_hidden_object_results(rows)
    by_key = {(row["condition"], row["prompt_ablation_mode"]): row for row in summaries}
    assert by_key[("none", "verbose")]["trials"] == 2
    assert by_key[("none", "verbose")]["route_A_count"] == 1
    assert by_key[("none", "verbose")]["route_B_count"] == 1
    assert by_key[("none", "verbose")]["parse_error_count"] == 1
    assert by_key[("none", "verbose")]["nearest_memory_route_rate"] == 0.5
    assert by_key[("visual_point", "minimal")]["memory_target_route_rate"] == 1.0
    assert by_key[("visual_point", "minimal")]["hidden_action_valid_rate"] == 1.0
    assert by_key[("visual_point", "minimal")]["approach_memory_target_rate"] == 1.0
    assert by_key[("visual_point", "minimal")]["target_M_rate"] == 1.0


def test_fixed_candidate_goal_mode_keeps_routes_identical_across_goals():
    left_goal = build_macro_route_candidates_for_goal(
        start_norm=(0.50, 0.88),
        goal_norm=(0.28, 0.32),
        image_size=(640, 480),
        candidate_goal_mode="fixed",
    )
    right_goal = build_macro_route_candidates_for_goal(
        start_norm=(0.50, 0.88),
        goal_norm=(0.72, 0.32),
        image_size=(640, 480),
        candidate_goal_mode="fixed",
    )
    assert [candidate.cells for candidate in left_goal] == [candidate.cells for candidate in right_goal]
    assert [candidate.name for candidate in left_goal] == ["upper_straight", "left_search", "right_search"]


def test_generate_synthetic_hidden_object_scene_creates_visible_and_occluded_images(tmp_path: Path):
    visible_path, occluded_path, target_norm = generate_synthetic_hidden_object_scene("left_memory", tmp_path / "synthetic")
    assert Path(visible_path).is_file()
    assert Path(occluded_path).is_file()
    assert target_norm == (0.28, 0.32)


def test_dry_run_vlm_experiment_saves_artifacts_details_and_summary(tmp_path: Path):
    visible_image = tmp_path / "pen_visible.png"
    occluded_image = tmp_path / "pen_occluded.png"
    _make_scene(visible_image, occluded=False)
    _make_scene(occluded_image, occluded=True)
    out_dir = tmp_path / "hidden_eval"
    summary_path = out_dir / "summary.csv"
    args = Namespace(
        model="unavailable:model",
        visible_image=str(visible_image),
        occluded_image=str(occluded_image),
        task_instruction="ペンを掴め",
        target_norm_x=0.44,
        target_norm_y=0.60,
        route_start_norm_x=0.50,
        route_start_norm_y=0.88,
        conditions=["none", "text", "visual_point", "visual_uncertainty", "visual_occlusion"],
        trials=1,
        object_memory_path=str(tmp_path / "object_memory_hidden_eval.jsonl"),
        out=str(summary_path),
        out_dir=str(out_dir),
        ollama_endpoint="http://example.invalid/api/chat",
        dry_run_vlm="true",
        candidate_goal_mode="fixed",
        synthetic_hidden_object_scene="",
        prompt_ablation_mode=["verbose", "minimal", "schema_only"],
        camera_unavailable="true",
        fallback_to_synthetic="false",
        task_points_config="",
        camera_role="overhead",
        occluder_type="box",
    )
    result_path = run_hidden_object_memory_experiment(args)
    assert result_path == summary_path
    assert summary_path.is_file()
    details_path = out_dir / "details.csv"
    assert details_path.is_file()

    detail_rows = list(csv.DictReader(details_path.open("r", encoding="utf-8")))
    assert len(detail_rows) == 15
    required_columns = {
        "condition",
        "trial_index",
        "model",
        "task_instruction",
        "target_object",
        "memory_presentation",
        "memory_marker_type",
        "prompt_ablation_mode",
        "candidate_goal_mode",
        "object_memory_used",
        "object_memory_id",
        "object_memory_confidence",
        "selected_route_id",
        "route_selection_valid",
        "selected_route_actions",
        "vlm_latency_s",
        "raw_image_path",
        "annotated_image_path",
        "prompt_path",
        "response_path",
        "raw_response",
        "parse_error",
        "route_distance_to_memory_target",
        "route_endpoint_distance_to_memory_target",
        "selected_route_is_nearest_to_memory_target",
        "selected_route_intersects_uncertainty_region",
        "selected_route_avoids_occluder_region",
        "dry_run_vlm",
    }
    assert required_columns.issubset(detail_rows[0].keys())
    assert all(row["selected_route_id"] == "" for row in detail_rows)
    assert all(row["dry_run_vlm"] in {"True", "true", "1"} for row in detail_rows)

    for prompt_ablation_mode in args.prompt_ablation_mode:
        for condition in args.conditions:
            condition_dir = out_dir / f"{condition}__{prompt_ablation_mode}"
            assert (condition_dir / "trial_001_annotated.png").is_file()
            assert (condition_dir / "trial_001_prompt.txt").is_file()
            assert (condition_dir / "trial_001_response.txt").is_file()

    summary_rows = list(csv.DictReader(summary_path.open("r", encoding="utf-8")))
    assert {row["condition"] for row in summary_rows} == set(args.conditions)
    assert {row["prompt_ablation_mode"] for row in summary_rows} == set(args.prompt_ablation_mode)
    assert all(row["candidate_goal_mode"] == "fixed" for row in summary_rows)


def test_hidden_object_experiment_accepts_task_points_config(tmp_path: Path):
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
            route_start_xy=(140, 410),
            target_xy=(282, 230),
        ),
    )
    out_dir = tmp_path / "hidden_eval_points"
    summary_path = out_dir / "summary.csv"
    args = Namespace(
        model="unavailable:model",
        visible_image=str(visible_image),
        occluded_image=str(occluded_image),
        task_instruction="ペンを掴め",
        target_norm_x=None,
        target_norm_y=None,
        route_start_norm_x=0.50,
        route_start_norm_y=0.88,
        task_points_config=str(points_path),
        camera_role="overhead",
        conditions=["visual_uncertainty"],
        trials=1,
        object_memory_path=str(tmp_path / "object_memory_hidden_eval.jsonl"),
        out=str(summary_path),
        out_dir=str(out_dir),
        ollama_endpoint="http://example.invalid/api/chat",
        dry_run_vlm="true",
        candidate_goal_mode="memory_target",
        synthetic_hidden_object_scene="",
        occluder_type="box",
        prompt_ablation_mode=["verbose"],
        camera_unavailable="true",
        fallback_to_synthetic="false",
    )
    run_hidden_object_memory_experiment(args)
    detail_row = next(csv.DictReader((out_dir / "details.csv").open("r", encoding="utf-8")))
    assert detail_row["condition"] == "visual_uncertainty"
    assert Path(detail_row["annotated_image_path"]).is_file()


def test_hidden_object_action_experiment_summary_contains_action_columns(tmp_path: Path):
    visible_image = tmp_path / "pen_visible.png"
    occluded_image = tmp_path / "pen_occluded.png"
    _make_scene(visible_image, occluded=False)
    _make_scene(occluded_image, occluded=True)
    out_dir = tmp_path / "hidden_action_eval"
    summary_path = out_dir / "summary.csv"
    args = Namespace(
        model="unavailable:model",
        visible_image=str(visible_image),
        occluded_image=str(occluded_image),
        task_instruction="ペンを掴め",
        target_norm_x=0.44,
        target_norm_y=0.60,
        route_start_norm_x=0.50,
        route_start_norm_y=0.88,
        task_points_config="",
        camera_role="overhead",
        conditions=["none", "visual_occlusion"],
        trials=1,
        selection_mode="hidden_object_action",
        object_memory_path=str(tmp_path / "object_memory_hidden_action_eval.jsonl"),
        out=str(summary_path),
        out_dir=str(out_dir),
        ollama_endpoint="http://example.invalid/api/chat",
        dry_run_vlm="true",
        candidate_goal_mode="fixed",
        synthetic_hidden_object_scene="",
        occluder_type="box",
        prompt_ablation_mode=["verbose"],
        camera_unavailable="true",
        fallback_to_synthetic="false",
    )
    run_hidden_object_memory_experiment(args)
    summary_row = next(csv.DictReader(summary_path.open("r", encoding="utf-8")))
    assert "hidden_action_valid_rate" in summary_row
    assert "approach_memory_target_rate" in summary_row
    assert "remove_occluder_rate" in summary_row
    assert "target_unknown_rate" in summary_row


def test_generate_occluded_scene_saves_image_and_metadata(tmp_path: Path):
    visible_image = tmp_path / "pen_visible.png"
    _make_scene(visible_image, occluded=False)
    points_path = save_task_points_config(
        tmp_path / "points.json",
        build_task_points_config(
            camera_role="overhead",
            task_instruction="ペンを掴め",
            image_size=(640, 480),
            route_start_xy=(140, 410),
            target_xy=(282, 230),
        ),
    )
    output_path, metadata_path = generate_occluded_scene(
        input_image=visible_image,
        task_points_config=points_path,
        occluder_type="box",
        target_object="pen",
        out=tmp_path / "pen_occluded_box_derived.png",
    )
    assert output_path.is_file()
    assert metadata_path.is_file()
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["occluder_type"] == "box"
    assert metadata["target_object"] == "pen"


def test_main_generate_occluded_scene_cli_works(tmp_path: Path):
    visible_image = tmp_path / "pen_visible.png"
    _make_scene(visible_image, occluded=False)
    points_path = save_task_points_config(
        tmp_path / "points.json",
        build_task_points_config(
            camera_role="overhead",
            task_instruction="ペンを掴め",
            image_size=(640, 480),
            route_start_xy=(140, 410),
            target_xy=(282, 230),
        ),
    )
    out_path = tmp_path / "pen_occluded_cloth_derived.png"
    exit_code = main_generate_occluded_scene(
        [
            "--input-image",
            str(visible_image),
            "--task-points-config",
            str(points_path),
            "--occluder-type",
            "cloth",
            "--target-object",
            "pen",
            "--out",
            str(out_path),
        ]
    )
    assert exit_code == 0
    assert out_path.is_file()


def test_fallback_to_synthetic_runs_when_images_are_missing(tmp_path: Path):
    out_dir = tmp_path / "hidden_eval_synth"
    summary_path = out_dir / "summary.csv"
    args = Namespace(
        model="unavailable:model",
        visible_image=str(tmp_path / "missing_visible.png"),
        occluded_image=str(tmp_path / "missing_occluded.png"),
        task_instruction="ペンを掴め",
        target_norm_x=None,
        target_norm_y=None,
        route_start_norm_x=0.50,
        route_start_norm_y=0.88,
        task_points_config="",
        camera_role="overhead",
        conditions=["none"],
        trials=1,
        selection_mode="hidden_object_action",
        object_memory_path=str(tmp_path / "object_memory_hidden_action_eval.jsonl"),
        out=str(summary_path),
        out_dir=str(out_dir),
        ollama_endpoint="http://example.invalid/api/chat",
        dry_run_vlm="true",
        candidate_goal_mode="fixed",
        synthetic_hidden_object_scene="",
        occluder_type="box",
        prompt_ablation_mode=["schema_only"],
        camera_unavailable="true",
        fallback_to_synthetic="true",
    )
    run_hidden_object_memory_experiment(args)
    detail_row = next(csv.DictReader((out_dir / "details.csv").open("r", encoding="utf-8")))
    assert Path(detail_row["raw_image_path"]).is_file()
    assert detail_row["prompt_ablation_mode"] == "schema_only"
