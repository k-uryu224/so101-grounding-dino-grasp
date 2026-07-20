#!/usr/bin/env python

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from argparse import Namespace
from pathlib import Path
from typing import Any

from PIL import Image

from lerobot.research.occluded_scene_generator import generate_occluded_scene
from lerobot.research.local_llm_grid import parse_bool_arg, save_csv
from lerobot.research.object_memory import extract_target_object, load_object_memory
from lerobot.research.robot_real import build_macro_route_candidates_for_goal, run_robot_vlm_demo
from lerobot.research.task_points import TaskPointsConfig, load_task_points_config


CONDITION_MAP: dict[str, tuple[str, str | None]] = {
    "none": ("none", None),
    "text": ("text", None),
    "visual_point": ("visual", "point"),
    "visual_uncertainty": ("visual", "uncertainty"),
    "visual_occlusion": ("visual", "occlusion"),
}

SYNTHETIC_SCENES: dict[str, dict[str, Any]] = {
    "left_memory": {"target_norm": (0.28, 0.32), "occluder_norm": (0.46, 0.40, 0.18, 0.12)},
    "right_memory": {"target_norm": (0.72, 0.32), "occluder_norm": (0.36, 0.40, 0.18, 0.12)},
    "occluded_center": {"target_norm": (0.50, 0.28), "occluder_norm": (0.40, 0.30, 0.20, 0.16)},
}


def resolve_hidden_object_condition(name: str) -> tuple[str, str | None]:
    normalized = name.strip().lower()
    if normalized not in CONDITION_MAP:
        raise ValueError(f"Unsupported hidden-object condition: {name}")
    return CONDITION_MAP[normalized]


def generate_synthetic_hidden_object_scene(scene_name: str, output_dir: Path) -> tuple[str, str, tuple[float, float]]:
    if scene_name not in SYNTHETIC_SCENES:
        raise ValueError(f"Unsupported synthetic hidden-object scene: {scene_name}")
    output_dir.mkdir(parents=True, exist_ok=True)
    visible_path = output_dir / f"{scene_name}_visible.png"
    occluded_path = output_dir / f"{scene_name}_occluded.png"
    target_norm_x, target_norm_y = SYNTHETIC_SCENES[scene_name]["target_norm"]
    occ_left, occ_top, occ_w, occ_h = SYNTHETIC_SCENES[scene_name]["occluder_norm"]

    def _render(path: Path, *, occluded: bool) -> None:
        image = Image.new("RGB", (640, 480), color=(236, 239, 241))
        for x in range(60, 580):
            for y in range(350, 430):
                image.putpixel((x, y), (214, 205, 190))
        if not occluded:
            cx = int(round(target_norm_x * 640))
            cy = int(round(target_norm_y * 480))
            for dx in range(-20, 21):
                for dy in range(-7, 8):
                    image.putpixel((cx + dx, cy + dy), (35, 95, 210))
        left = int(round(occ_left * 640))
        top = int(round(occ_top * 480))
        width = int(round(occ_w * 640))
        height = int(round(occ_h * 480))
        for x in range(left, min(639, left + width)):
            for y in range(top, min(479, top + height)):
                image.putpixel((x, y), (200, 214, 220))
        image.save(path)

    _render(visible_path, occluded=False)
    _render(occluded_path, occluded=True)
    return str(visible_path), str(occluded_path), (target_norm_x, target_norm_y)


def _build_demo_args(
    *,
    model: str,
    visible_image: str,
    occluded_image: str,
    task_instruction: str,
    target_norm_x: float | None,
    target_norm_y: float | None,
    route_start_norm_x: float,
    route_start_norm_y: float,
    object_memory_path: str,
    out_dir: Path,
    condition_name: str,
    memory_presentation: str,
    memory_marker_type: str | None,
    dry_run_vlm: bool,
    visible_bootstrap: bool,
    trial_index: int,
    ollama_endpoint: str,
    candidate_goal_mode: str,
    task_points_config: str,
    camera_role: str,
    occluder_type: str,
    selection_mode: str,
    prompt_ablation_mode: str,
    camera_unavailable: bool,
) -> Namespace:
    image_path = visible_image if visible_bootstrap else occluded_image
    return Namespace(
        model=model,
        task_instruction=task_instruction,
        condition="memory_guided_route_candidates",
        selection_mode=selection_mode,
        robot_backend="dryrun",
        camera_backend="dummy",
        camera_index=0,
        camera_role=camera_role,
        camera_config="results/camera_config.json",
        observation_source="image_file",
        input_image=image_path,
        task_points_config=task_points_config,
        target_x=None,
        target_y=None,
        target_norm_x=target_norm_x if visible_bootstrap else None,
        target_norm_y=target_norm_y if visible_bootstrap else None,
        route_start_norm_x=route_start_norm_x,
        route_start_norm_y=route_start_norm_y,
        memory_presentation=memory_presentation,
        memory_marker_type=memory_marker_type or "point",
        candidate_goal_mode=candidate_goal_mode,
        prompt_ablation_mode=prompt_ablation_mode,
        use_object_memory="false" if visible_bootstrap or condition_name == "none" else "true",
        update_object_memory="true" if visible_bootstrap else "false",
        dry_run_vlm="true" if dry_run_vlm and not visible_bootstrap else "false",
        camera_unavailable="true" if camera_unavailable else "false",
        object_memory_path=object_memory_path,
        object_memory_confidence=1.0,
        object_memory_note=f"hidden_object_eval:{condition_name}:trial_{trial_index:03d}",
        visibility_state="visible" if visible_bootstrap else "occluded",
        occluder_type=occluder_type,
        enable_robot=False,
        robot_port=None,
        robot_id="so101_route_demo",
        robot_type="so101_follower",
        speed="low",
        max_actions=1,
        max_route_actions=5,
        forced_action="",
        forced_route="B" if visible_bootstrap and selection_mode == "route" else "",
        require_confirmation="false",
        require_calibration="false",
        calibration_csv="results/robot_motion_calibration.csv",
        ask_operator_feedback="false",
        scenario="memory_detour_5x5",
        ollama_endpoint=ollama_endpoint,
        json_mode="true",
        min_confidence=0.0,
        out_dir=out_dir,
    )


def _choose_existing_path(*candidates: str) -> str:
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate
    return ""


def _default_visible_image_candidate() -> str:
    return "results/task_scenes/pen_visible.png"


def _default_occluded_image_candidates(occluder_type: str) -> list[str]:
    suffix = occluder_type.strip().lower() if occluder_type else "unknown"
    candidates = [
        f"results/task_scenes/pen_occluded_{suffix}.png",
        f"results/task_scenes/pen_occluded_{suffix}_derived.png",
    ]
    if suffix not in {"box", "cloth", "hand"}:
        candidates.extend(
            [
                "results/task_scenes/pen_occluded_box.png",
                "results/task_scenes/pen_occluded_box_derived.png",
                "results/task_scenes/pen_occluded_cloth.png",
                "results/task_scenes/pen_occluded_cloth_derived.png",
            ]
        )
    return candidates


def _resolve_target_norms(
    *,
    args: argparse.Namespace,
    points_config: TaskPointsConfig | None,
) -> tuple[float | None, float | None]:
    target_norm_x = args.target_norm_x
    target_norm_y = args.target_norm_y
    if points_config is not None and points_config.target is not None:
        if target_norm_x is None:
            target_norm_x = points_config.target.norm_x
        if target_norm_y is None:
            target_norm_y = points_config.target.norm_y
    return target_norm_x, target_norm_y


def _resolve_experiment_images(
    *,
    args: argparse.Namespace,
    out_dir: Path,
    points_config: TaskPointsConfig | None,
    target_object: str,
) -> tuple[str, str, float | None, float | None]:
    visible_image = _choose_existing_path(args.visible_image, _default_visible_image_candidate())
    occluded_candidates = [args.occluded_image] if getattr(args, "occluded_image", "") else []
    occluded_candidates.extend(_default_occluded_image_candidates(getattr(args, "occluder_type", "unknown")))
    occluded_image = _choose_existing_path(*occluded_candidates)
    target_norm_x, target_norm_y = _resolve_target_norms(args=args, points_config=points_config)

    if getattr(args, "synthetic_hidden_object_scene", ""):
        visible_image, occluded_image, synthetic_target = generate_synthetic_hidden_object_scene(
            args.synthetic_hidden_object_scene,
            out_dir / "synthetic_scenes",
        )
        if target_norm_x is None:
            target_norm_x = synthetic_target[0]
        if target_norm_y is None:
            target_norm_y = synthetic_target[1]
        return visible_image, occluded_image, target_norm_x, target_norm_y

    if not visible_image and parse_bool_arg(getattr(args, "fallback_to_synthetic", "false")):
        visible_image, occluded_image, synthetic_target = generate_synthetic_hidden_object_scene("occluded_center", out_dir / "synthetic_scenes")
        if target_norm_x is None:
            target_norm_x = synthetic_target[0]
        if target_norm_y is None:
            target_norm_y = synthetic_target[1]
        return visible_image, occluded_image, target_norm_x, target_norm_y

    if not visible_image:
        raise FileNotFoundError("Visible image was not found and synthetic fallback is disabled.")

    if not occluded_image and points_config is not None:
        derived_dir = out_dir / "derived_scenes"
        derived_dir.mkdir(parents=True, exist_ok=True)
        derived_path = derived_dir / f"{target_object}_occluded_{getattr(args, 'occluder_type', 'unknown')}_derived.png"
        generate_occluded_scene(
            input_image=visible_image,
            task_points_config=points_config,
            occluder_type=getattr(args, "occluder_type", "unknown"),
            target_object=target_object,
            out=derived_path,
        )
        occluded_image = str(derived_path)

    if not occluded_image and parse_bool_arg(getattr(args, "fallback_to_synthetic", "false")):
        visible_image, occluded_image, synthetic_target = generate_synthetic_hidden_object_scene("occluded_center", out_dir / "synthetic_scenes")
        if target_norm_x is None:
            target_norm_x = synthetic_target[0]
        if target_norm_y is None:
            target_norm_y = synthetic_target[1]
        return visible_image, occluded_image, target_norm_x, target_norm_y

    if (target_norm_x is None or target_norm_y is None) and parse_bool_arg(getattr(args, "fallback_to_synthetic", "false")):
        visible_image, occluded_image, synthetic_target = generate_synthetic_hidden_object_scene("occluded_center", out_dir / "synthetic_scenes")
        if target_norm_x is None:
            target_norm_x = synthetic_target[0]
        if target_norm_y is None:
            target_norm_y = synthetic_target[1]
        return visible_image, occluded_image, target_norm_x, target_norm_y

    if not occluded_image:
        raise FileNotFoundError("Occluded image was not found and no derived or synthetic fallback was available.")

    return visible_image, occluded_image, target_norm_x, target_norm_y


def _read_single_csv_row(path: Path) -> dict[str, str]:
    return next(csv.DictReader(path.open("r", encoding="utf-8")))


def _copy_artifact(source: str, destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    return str(destination)


def _safe_float(value: str | None) -> float | None:
    if value in {None, ""}:
        return None
    return float(value)


def _safe_bool(value: str | None) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _is_valid_json(raw_response: str) -> bool:
    if not raw_response.strip():
        return False
    try:
        payload = json.loads(raw_response)
    except json.JSONDecodeError:
        return False
    return isinstance(payload, dict)


def _route_goal_norm_from_row(row: dict[str, str]) -> tuple[float, float]:
    target_norm_x = _safe_float(row.get("target_norm_x"))
    target_norm_y = _safe_float(row.get("target_norm_y"))
    if target_norm_x is not None and target_norm_y is not None:
        return target_norm_x, target_norm_y
    return 0.50, 0.16


def _route_endpoint_for_selection(
    *,
    selected_route_id: str,
    route_start_norm_x: float,
    route_start_norm_y: float,
    route_goal_norm: tuple[float, float],
    image_size: tuple[int, int],
    candidate_goal_mode: str,
) -> tuple[int, int] | None:
    if not selected_route_id:
        return None
    candidates = build_macro_route_candidates_for_goal(
        start_norm=(route_start_norm_x, route_start_norm_y),
        goal_norm=route_goal_norm,
        image_size=image_size,
        candidate_goal_mode=candidate_goal_mode,
    )
    for candidate in candidates:
        if candidate.route_id == selected_route_id and candidate.cells:
            return candidate.cells[-1]
    return None


def _route_candidates_for_metrics(
    *,
    route_start_norm_x: float,
    route_start_norm_y: float,
    route_goal_norm: tuple[float, float],
    image_size: tuple[int, int],
    candidate_goal_mode: str,
):
    return build_macro_route_candidates_for_goal(
        start_norm=(route_start_norm_x, route_start_norm_y),
        goal_norm=route_goal_norm,
        image_size=image_size,
        candidate_goal_mode=candidate_goal_mode,
    )


def _route_polyline_distance(candidate, point: tuple[int, int]) -> float:
    return round(min(math.dist(cell, point) for cell in candidate.cells), 3)


def _uncertainty_radius(confidence: float, width: int) -> float:
    return float(max(20, int(width * (0.05 + (1.0 - confidence) * 0.14))))


def _route_intersects_uncertainty_region(candidate, center: tuple[int, int], radius: float) -> bool:
    return any(math.dist(cell, center) <= radius for cell in candidate.cells)


def _default_occluder_region(center: tuple[int, int]) -> tuple[int, int, int, int]:
    cx, cy = center
    return (cx - 90, cy - 55, cx + 90, cy + 25)


def _route_intersects_rect(candidate, rect: tuple[int, int, int, int]) -> bool:
    left, top, right, bottom = rect
    return any(left <= cell[0] <= right and top <= cell[1] <= bottom for cell in candidate.cells)


def _distance(a: tuple[int, int] | None, b: tuple[int, int] | None) -> float | None:
    if a is None or b is None:
        return None
    return round(math.dist(a, b), 3)


def aggregate_hidden_object_results(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    condition_keys = sorted({(str(row["condition"]), str(row.get("prompt_ablation_mode", "verbose"))) for row in rows})
    action_types = [
        "approach_visible_target",
        "approach_memory_target",
        "search_memory_region",
        "remove_occluder",
        "ask_for_observation",
    ]
    target_ids = ["T", "M", "unknown"]
    for condition, prompt_ablation_mode in condition_keys:
        condition_rows = [
            row
            for row in rows
            if row["condition"] == condition and str(row.get("prompt_ablation_mode", "verbose")) == prompt_ablation_mode
        ]
        trials = len(condition_rows)
        route_counts = {route_id: sum(1 for row in condition_rows if row.get("selected_route_id") == route_id) for route_id in ("A", "B", "C")}
        valid_json_count = sum(1 for row in condition_rows if row.get("valid_json"))
        route_valid_count = sum(1 for row in condition_rows if row.get("route_selection_valid"))
        hidden_action_valid_count = sum(1 for row in condition_rows if row.get("hidden_action_valid"))
        memory_target_count = sum(1 for row in condition_rows if row.get("selected_route_reaches_memory_target"))
        parse_error_count = sum(1 for row in condition_rows if str(row.get("parse_error", "")).strip())
        latencies = [float(row["vlm_latency_s"]) for row in condition_rows if row.get("vlm_latency_s") not in {"", None}]
        summary = {
            "condition": condition,
            "prompt_ablation_mode": prompt_ablation_mode,
            "selection_mode": condition_rows[0].get("selection_mode", ""),
            "candidate_goal_mode": condition_rows[0].get("candidate_goal_mode", ""),
            "trials": trials,
            "valid_json_rate": round(valid_json_count / trials, 4) if trials else 0.0,
            "route_selection_valid_rate": round(route_valid_count / trials, 4) if trials else 0.0,
            "hidden_action_valid_rate": round(hidden_action_valid_count / trials, 4) if trials else 0.0,
            "route_A_count": route_counts["A"],
            "route_B_count": route_counts["B"],
            "route_C_count": route_counts["C"],
            "route_A_rate": round(route_counts["A"] / trials, 4) if trials else 0.0,
            "route_B_rate": round(route_counts["B"] / trials, 4) if trials else 0.0,
            "route_C_rate": round(route_counts["C"] / trials, 4) if trials else 0.0,
            "memory_target_route_rate": round(memory_target_count / trials, 4) if trials else 0.0,
            "nearest_memory_route_rate": round(sum(1 for row in condition_rows if row.get("selected_route_is_nearest_to_memory_target")) / trials, 4) if trials else 0.0,
            "uncertainty_region_route_rate": round(sum(1 for row in condition_rows if row.get("selected_route_intersects_uncertainty_region")) / trials, 4) if trials else 0.0,
            "occluder_avoidance_rate": round(sum(1 for row in condition_rows if row.get("selected_route_avoids_occluder_region")) / trials, 4) if trials else 0.0,
            "avg_latency_s": round(sum(latencies) / len(latencies), 4) if latencies else 0.0,
            "parse_error_count": parse_error_count,
        }
        for action_type in action_types:
            count = sum(1 for row in condition_rows if row.get("selected_action_type") == action_type)
            summary[f"{action_type}_rate"] = round(count / trials, 4) if trials else 0.0
        for target_id in target_ids:
            count = sum(1 for row in condition_rows if row.get("selected_target_id") == target_id)
            suffix = target_id if target_id != "unknown" else "unknown"
            summary[f"target_{suffix}_rate"] = round(count / trials, 4) if trials else 0.0
        summaries.append(summary)
    return summaries


def run_hidden_object_memory_experiment(args: argparse.Namespace) -> Path:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = Path(args.out) if args.out else out_dir / "summary.csv"
    details_path = out_dir / "details.csv"
    object_memory_path = Path(args.object_memory_path)
    if object_memory_path.exists():
        object_memory_path.unlink()

    route_start_norm_x = args.route_start_norm_x
    route_start_norm_y = args.route_start_norm_y
    camera_role = getattr(args, "camera_role", "overhead")
    occluder_type = getattr(args, "occluder_type", "unknown")
    selection_mode = getattr(args, "selection_mode", "route")
    task_points_config = getattr(args, "task_points_config", "")
    points_config: TaskPointsConfig | None = load_task_points_config(task_points_config) if task_points_config else None
    target_object = extract_target_object(args.task_instruction)
    visible_image, occluded_image, target_norm_x, target_norm_y = _resolve_experiment_images(
        args=args,
        out_dir=out_dir,
        points_config=points_config,
        target_object=target_object,
    )
    if task_points_config:
        if points_config is not None and points_config.route_start is not None:
            route_start_norm_x = points_config.route_start.norm_x
            route_start_norm_y = points_config.route_start.norm_y
    if target_norm_x is None or target_norm_y is None:
        raise ValueError("target-norm-x and target-norm-y are required unless provided by a synthetic scene or task-points-config")

    visible_bootstrap_dir = out_dir / "visible_memory_bootstrap"
    visible_bootstrap_dir.mkdir(parents=True, exist_ok=True)
    visible_args = _build_demo_args(
        model=args.model,
        visible_image=visible_image,
        occluded_image=occluded_image,
        task_instruction=args.task_instruction,
        target_norm_x=target_norm_x,
        target_norm_y=target_norm_y,
        route_start_norm_x=route_start_norm_x,
        route_start_norm_y=route_start_norm_y,
        object_memory_path=str(object_memory_path),
        out_dir=visible_bootstrap_dir,
        condition_name="visible_bootstrap",
        memory_presentation="none",
        memory_marker_type="point",
        dry_run_vlm=False,
        visible_bootstrap=True,
        trial_index=0,
        ollama_endpoint=args.ollama_endpoint,
        candidate_goal_mode="memory_target",
        task_points_config=task_points_config,
        camera_role=camera_role,
        occluder_type=occluder_type,
        selection_mode="route",
        prompt_ablation_mode="verbose",
        camera_unavailable=parse_bool_arg(getattr(args, "camera_unavailable", "false")),
    )
    run_robot_vlm_demo(visible_args)
    latest_memory = load_object_memory(object_memory_path)[-1]
    with Image.open(visible_image) as visible_image_handle:
        visible_image_size = visible_image_handle.size
    memory_target_px = (
        latest_memory.last_seen_x if latest_memory.last_seen_x is not None else int(round((latest_memory.last_seen_norm_x or target_norm_x) * visible_image_size[0])),
        latest_memory.last_seen_y if latest_memory.last_seen_y is not None else int(round((latest_memory.last_seen_norm_y or target_norm_y) * visible_image_size[1])),
    )
    visible_target_px = (
        int(round(target_norm_x * visible_image_size[0])),
        int(round(target_norm_y * visible_image_size[1])),
    )

    details_rows: list[dict[str, Any]] = []
    prompt_ablation_modes = getattr(args, "prompt_ablation_mode", ["verbose"])
    if isinstance(prompt_ablation_modes, str):
        prompt_ablation_modes = [prompt_ablation_modes]
    for prompt_ablation_mode in prompt_ablation_modes:
        for condition_name in args.conditions:
            memory_presentation, marker_type = resolve_hidden_object_condition(condition_name)
            condition_dir = out_dir / f"{condition_name}__{prompt_ablation_mode}"
            condition_dir.mkdir(parents=True, exist_ok=True)
            for trial_index in range(1, args.trials + 1):
                run_dir = condition_dir / f"trial_{trial_index:03d}_run"
                demo_args = _build_demo_args(
                    model=args.model,
                    visible_image=visible_image,
                    occluded_image=occluded_image,
                    task_instruction=args.task_instruction,
                    target_norm_x=target_norm_x,
                    target_norm_y=target_norm_y,
                    route_start_norm_x=route_start_norm_x,
                    route_start_norm_y=route_start_norm_y,
                    object_memory_path=str(object_memory_path),
                    out_dir=run_dir,
                    condition_name=condition_name,
                    memory_presentation=memory_presentation,
                    memory_marker_type=marker_type,
                    dry_run_vlm=parse_bool_arg(args.dry_run_vlm),
                    visible_bootstrap=False,
                    trial_index=trial_index,
                    ollama_endpoint=args.ollama_endpoint,
                    candidate_goal_mode=args.candidate_goal_mode,
                    task_points_config=task_points_config,
                    camera_role=camera_role,
                    occluder_type=occluder_type,
                    selection_mode=selection_mode,
                    prompt_ablation_mode=prompt_ablation_mode,
                    camera_unavailable=parse_bool_arg(getattr(args, "camera_unavailable", "false")),
                )
                csv_path = run_robot_vlm_demo(demo_args)
                row = _read_single_csv_row(csv_path)

                raw_image_copy = _copy_artifact(row["raw_image_path"], condition_dir / f"trial_{trial_index:03d}_raw.png")
                annotated_image_copy = _copy_artifact(row["annotated_image_path"], condition_dir / f"trial_{trial_index:03d}_annotated.png")
                prompt_path = condition_dir / f"trial_{trial_index:03d}_prompt.txt"
                prompt_path.write_text(row.get("prompt_text", ""), encoding="utf-8")
                response_path = condition_dir / f"trial_{trial_index:03d}_response.txt"
                response_path.write_text(row.get("vlm_output", ""), encoding="utf-8")
                with Image.open(raw_image_copy) as raw_image:
                    raw_image_size = raw_image.size

                route_goal_norm = _route_goal_norm_from_row(row)
                route_endpoint = _route_endpoint_for_selection(
                    selected_route_id=row.get("selected_route_id", ""),
                    route_start_norm_x=float(row.get("route_start_norm_x", route_start_norm_x)),
                    route_start_norm_y=float(row.get("route_start_norm_y", route_start_norm_y)),
                    route_goal_norm=route_goal_norm,
                    image_size=raw_image_size,
                    candidate_goal_mode=args.candidate_goal_mode,
                )
                candidates = _route_candidates_for_metrics(
                    route_start_norm_x=float(row.get("route_start_norm_x", route_start_norm_x)),
                    route_start_norm_y=float(row.get("route_start_norm_y", route_start_norm_y)),
                    route_goal_norm=route_goal_norm,
                    image_size=raw_image_size,
                    candidate_goal_mode=args.candidate_goal_mode,
                )
                selected_candidate = next((candidate for candidate in candidates if candidate.route_id == row.get("selected_route_id", "")), None)
                distance_to_memory = _distance(route_endpoint, memory_target_px)
                distance_to_visible = _distance(route_endpoint, visible_target_px)
                reaches_memory_target = distance_to_memory is not None and distance_to_memory <= 48.0
                route_distance_to_memory = _route_polyline_distance(selected_candidate, memory_target_px) if selected_candidate is not None else None
                route_endpoint_distances = {
                    candidate.route_id: _distance(candidate.cells[-1], memory_target_px) for candidate in candidates if candidate.cells
                }
                nearest_route_id = min(
                    (route_id for route_id, value in route_endpoint_distances.items() if value is not None),
                    key=lambda route_id: route_endpoint_distances[route_id],
                    default="",
                )
                selected_route_is_nearest = bool(row.get("selected_route_id")) and row.get("selected_route_id") == nearest_route_id
                uncertainty_radius = _uncertainty_radius(float(row.get("object_memory_confidence") or 1.0), raw_image_size[0])
                intersects_uncertainty = (
                    selected_candidate is not None
                    and row.get("memory_marker_type") == "uncertainty"
                    and _route_intersects_uncertainty_region(selected_candidate, memory_target_px, uncertainty_radius)
                )
                occluder_region = _default_occluder_region(memory_target_px)
                avoids_occluder = (
                    selected_candidate is not None
                    and row.get("memory_marker_type") == "occlusion"
                    and not _route_intersects_rect(selected_candidate, occluder_region)
                )
                valid_json = _is_valid_json(row.get("vlm_output", ""))
                parse_error = ""
                if not parse_bool_arg(args.dry_run_vlm) and not valid_json:
                    parse_error = row.get("error_message", "") or "response was not valid JSON"
                elif row.get("selection_mode") == "hidden_object_action" and row.get("hidden_action_parse_error", ""):
                    parse_error = row.get("hidden_action_parse_error", "")

                details_rows.append(
                    {
                        "condition": condition_name,
                        "prompt_ablation_mode": prompt_ablation_mode,
                        "selection_mode": row.get("selection_mode", selection_mode),
                        "candidate_goal_mode": args.candidate_goal_mode,
                        "trial_index": trial_index,
                        "model": args.model,
                        "task_instruction": args.task_instruction,
                        "target_object": target_object,
                        "memory_presentation": memory_presentation,
                        "memory_marker_type": marker_type or "",
                        "object_memory_used": _safe_bool(row.get("object_memory_used")),
                        "object_memory_id": row.get("object_memory_id", ""),
                        "object_memory_confidence": row.get("object_memory_confidence", ""),
                        "selected_route_id": row.get("selected_route_id", ""),
                        "route_selection_valid": _safe_bool(row.get("route_selection_valid")),
                        "selected_route_actions": row.get("selected_route_actions", ""),
                        "selected_target_id": row.get("selected_target_id", ""),
                        "selected_action_type": row.get("selected_action_type", ""),
                        "hidden_action_valid": _safe_bool(row.get("hidden_action_valid")),
                        "hidden_action_parse_error": row.get("hidden_action_parse_error", ""),
                        "vlm_latency_s": row.get("latency_vlm_sec", ""),
                        "raw_image_path": raw_image_copy,
                        "annotated_image_path": annotated_image_copy,
                        "prompt_path": str(prompt_path),
                        "response_path": str(response_path),
                        "raw_response": row.get("raw_response", row.get("vlm_output", "")),
                        "parse_error": parse_error,
                        "valid_json": valid_json,
                        "selected_route_reaches_memory_target": reaches_memory_target,
                        "route_distance_to_memory_target": route_distance_to_memory if route_distance_to_memory is not None else "",
                        "route_endpoint_distance_to_memory_target": distance_to_memory if distance_to_memory is not None else "",
                        "selected_route_distance_to_memory_target": distance_to_memory if distance_to_memory is not None else "",
                        "selected_route_distance_to_visible_target": distance_to_visible if distance_to_visible is not None else "",
                        "selected_route_is_nearest_to_memory_target": selected_route_is_nearest,
                        "selected_route_intersects_uncertainty_region": intersects_uncertainty,
                        "selected_route_avoids_occluder_region": avoids_occluder,
                        "dry_run_vlm": parse_bool_arg(args.dry_run_vlm),
                    }
                )

    save_csv(details_path, details_rows)
    summaries = aggregate_hidden_object_results(details_rows)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    save_csv(summary_path, summaries)
    return summary_path


def main_hidden_object_memory_experiment(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a hidden-object memory-presentation evaluation loop for VLM route selection.")
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--visible-image", default="")
    parser.add_argument("--occluded-image", default="")
    parser.add_argument("--task-instruction", required=True)
    parser.add_argument("--target-norm-x", type=float, default=None)
    parser.add_argument("--target-norm-y", type=float, default=None)
    parser.add_argument("--route-start-norm-x", type=float, default=0.50)
    parser.add_argument("--route-start-norm-y", type=float, default=0.88)
    parser.add_argument("--task-points-config", default="")
    parser.add_argument("--camera-role", default="overhead")
    parser.add_argument("--synthetic-hidden-object-scene", choices=tuple(SYNTHETIC_SCENES.keys()), default="")
    parser.add_argument("--conditions", nargs="+", default=["none", "text", "visual_point", "visual_uncertainty", "visual_occlusion"])
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--selection-mode", choices=("route", "hidden_object_action"), default="route")
    parser.add_argument("--prompt-ablation-mode", nargs="+", choices=("verbose", "minimal", "schema_only"), default=["verbose"])
    parser.add_argument("--candidate-goal-mode", choices=("fixed", "memory_target"), default="memory_target")
    parser.add_argument("--occluder-type", default="unknown")
    parser.add_argument("--camera-unavailable", default="false")
    parser.add_argument("--fallback-to-synthetic", default="false")
    parser.add_argument("--object-memory-path", default="results/object_memory_hidden_eval.jsonl")
    parser.add_argument("--out", default="results/hidden_object_memory_eval/summary.csv")
    parser.add_argument("--out-dir", default="results/hidden_object_memory_eval")
    parser.add_argument("--ollama-endpoint", default="http://localhost:11434/api/chat")
    parser.add_argument("--dry-run-vlm", default="false")
    args = parser.parse_args(argv)
    run_hidden_object_memory_experiment(args)
    return 0


def main_generate_occluded_scene(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate a derived occluded scene from a saved visible image and task points.")
    parser.add_argument("--input-image", required=True)
    parser.add_argument("--task-points-config", required=True)
    parser.add_argument("--occluder-type", default="box")
    parser.add_argument("--target-object", default="pen")
    parser.add_argument("--out", required=True)
    parser.add_argument("--metadata-out", default="")
    args = parser.parse_args(argv)
    generate_occluded_scene(
        input_image=args.input_image,
        task_points_config=args.task_points_config,
        occluder_type=args.occluder_type,
        target_object=args.target_object,
        out=args.out,
        metadata_out=args.metadata_out or None,
    )
    return 0


__all__ = [
    "aggregate_hidden_object_results",
    "main_generate_occluded_scene",
    "main_hidden_object_memory_experiment",
    "resolve_hidden_object_condition",
    "run_hidden_object_memory_experiment",
]
