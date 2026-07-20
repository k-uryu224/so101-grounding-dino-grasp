from __future__ import annotations

import argparse
import copy
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from lerobot.research.so101_act_dataset_prep import generate_so101_act_dataset_prep_audit

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "so101_lab" / "datasets" / "object_target_grasp_v1_10demo_merged_dataset_plan.json"
DEFAULT_BASELINE_PATH = REPO_ROOT / "configs" / "so101_lab" / "baselines" / "object_target_grasp_v1_10demo_set.json"
DEFAULT_MANIFEST_PATH = REPO_ROOT / "configs" / "so101_lab" / "training_manifests" / "object_target_grasp_v1_10demo_manifest.json"
DEFAULT_SMOKE_PLAN_PATH = REPO_ROOT / "results" / "so101_lab" / "act_smoke_train" / "object_target_grasp_v1_10demo_act_smoke_plan.json"
DEFAULT_DATASET_PREP_AUDIT_PATH = (
    REPO_ROOT / "results" / "so101_lab" / "act_dataset_prep_audit" / "object_target_grasp_v1_10demo_act_dataset_prep_audit.json"
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "so101_lab" / "merged_dataset_prep"
MERGED_DATASET_PREP_OUTPUT_DIR = DEFAULT_OUTPUT_DIR
DEFAULT_EXPORT_VALIDATION_PATH = (
    REPO_ROOT / "results" / "so101_lab" / "merged_dataset_prep" / "object_target_grasp_v1_10demo_merged_dataset_export_validation.json"
)


def generate_so101_merged_dataset_prep(
    *,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    baseline_path: str | Path = DEFAULT_BASELINE_PATH,
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    smoke_plan_path: str | Path = DEFAULT_SMOKE_PLAN_PATH,
    dataset_prep_audit_path: str | Path = DEFAULT_DATASET_PREP_AUDIT_PATH,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    dry_run: bool = True,
    write_manifest_only: bool = False,
    export: bool = False,
) -> tuple[dict[str, Any], Path, Path, Path]:
    config_path = Path(config_path)
    baseline_path = Path(baseline_path)
    manifest_path = Path(manifest_path)
    smoke_plan_path = Path(smoke_plan_path)
    dataset_prep_audit_path = Path(dataset_prep_audit_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config_payload = _read_json(config_path) or {}
    smoke_plan_payload = _read_json(smoke_plan_path) or {}
    dataset_prep_payload = _read_json(dataset_prep_audit_path) or {}
    baseline_payload = _read_json(baseline_path) or {}
    manifest_payload = _read_json(manifest_path) or {}

    if not smoke_plan_payload:
        _, _, smoke_plan_path_written, _ = _ensure_smoke_plan_ready(output_dir=smoke_plan_path.parent)
        smoke_plan_path = smoke_plan_path_written
        smoke_plan_payload = _read_json(smoke_plan_path) or {}

    if not dataset_prep_payload:
        _, _, dataset_prep_path_written, _ = generate_so101_act_dataset_prep_audit(output_dir=dataset_prep_audit_path.parent)
        dataset_prep_audit_path = dataset_prep_path_written
        dataset_prep_payload = _read_json(dataset_prep_audit_path) or {}

    smoke_rows = smoke_plan_payload.get("readiness_summary", {}) if isinstance(smoke_plan_payload, dict) else {}
    smoke_config = smoke_plan_payload.get("config_snapshot", {}) if isinstance(smoke_plan_payload, dict) else {}
    smoke_train_runs = list(smoke_config.get("train_runs", config_payload.get("train_runs", [])))
    smoke_val_runs = list(smoke_config.get("val_runs", config_payload.get("val_runs", [])))
    source_mapping_rows = dataset_prep_payload.get("rows", []) if isinstance(dataset_prep_payload, dict) else []
    source_rows_by_run = {row.get("run_id"): row for row in source_mapping_rows if isinstance(row, dict)}

    source_dataset_repo_ids = [
        row.get("dataset_repo_id", "")
        for row in source_mapping_rows
        if isinstance(row, dict) and row.get("dataset_repo_id")
    ]

    episode_index_mapping = []
    for merged_episode_index, run_id in enumerate(smoke_train_runs + smoke_val_runs):
        row = source_rows_by_run.get(run_id, {})
        split = "train" if run_id in smoke_train_runs else "val"
        episode_index_mapping.append(
            {
                "merged_episode_index": merged_episode_index,
                "source_episode_index": 0,
                "source_run_id": run_id,
                "source_dataset_repo_id": row.get("dataset_repo_id", ""),
                "source_dataset_root": row.get("dataset_root", ""),
                "source_wrapper_run_id": run_id,
                "split": split,
                "target_label": row.get("target_label", ""),
                "visual_target_grasp_result": row.get("visual_target_grasp_result", ""),
                "quality_note": row.get("quality_note", ""),
            }
        )

    dry_run_checks = _build_dry_run_checks(source_rows_by_run, smoke_train_runs + smoke_val_runs)
    merged_dataset_name = config_payload.get("merged_dataset_name", "so101-object-target-grasp-v1-10demo-merged")
    merged_dataset_repo_id = config_payload.get("merged_dataset_repo_id", "k-uryu/so101-object-target-grasp-v1-10demo-merged")
    merged_dataset_root = config_payload.get("merged_dataset_root", "results/lerobot_datasets/so101-object-target-grasp-v1-10demo-merged")

    plan = {
        "plan_name": config_payload.get("plan_name", "object_target_grasp_v1_10demo_merged_dataset_plan"),
        "set_name": config_payload.get("set_name", "object_target_grasp_v1_10demo_set"),
        "merged_dataset_name": merged_dataset_name,
        "merged_dataset_repo_id": merged_dataset_repo_id,
        "merged_dataset_root": merged_dataset_root,
        "push_to_hub": bool(config_payload.get("push_to_hub", False)),
        "source_runs": smoke_train_runs + smoke_val_runs,
        "source_datasets": _build_source_datasets(source_mapping_rows),
        "train_runs": smoke_train_runs,
        "val_runs": smoke_val_runs,
        "train_count": len(smoke_train_runs),
        "val_count": len(smoke_val_runs),
        "target_balance": config_payload.get("target_balance", {}),
        "episode_index_mapping": episode_index_mapping,
        "required_keys": config_payload.get("required_keys", _default_required_keys()),
        "observation_mapping": config_payload.get("observation_mapping", {}),
        "action_mapping": config_payload.get("action_mapping", {}),
        "camera_mapping": config_payload.get("camera_mapping", {}),
        "target_condition_metadata": config_payload.get("target_condition_metadata", []),
        "metadata_carryover_policy": config_payload.get("metadata_carryover_policy", {}),
        "quality_filter": config_payload.get("quality_filter", {}),
        "known_warnings": _merge_unique_lists(
            config_payload.get("known_warnings", []),
            [_camera_warning(config_payload)],
        ),
        "dry_run_only": bool(config_payload.get("dry_run_only", True)),
        "not_training_statement": config_payload.get(
            "not_training_statement",
            "This is not full training. It is a dry-run preparation step for a merged dataset.",
        ),
        "not_hardware_statement": config_payload.get(
            "not_hardware_statement",
            "This does not move the robot and does not require hardware access.",
        ),
        "dry_run_checks": dry_run_checks,
        "source_dataset_prep_audit_path": str(dataset_prep_audit_path),
        "source_smoke_plan_path": str(smoke_plan_path),
        "baseline_path": str(baseline_path),
        "manifest_path": str(manifest_path),
        "source_dataset_repo_ids": source_dataset_repo_ids,
        "source_metadata_summary": smoke_rows,
    }

    export_payload: dict[str, Any] | None = None
    export_validation_path = DEFAULT_EXPORT_VALIDATION_PATH
    if export:
        export_payload, export_validation_path = _export_so101_merged_dataset(
            plan=plan,
            source_rows_by_run=source_rows_by_run,
            ordered_runs=smoke_train_runs + smoke_val_runs,
            export_validation_path=export_validation_path,
        )

    json_path = output_dir / "object_target_grasp_v1_10demo_merged_dataset_plan.json"
    md_path = output_dir / "object_target_grasp_v1_10demo_merged_dataset_plan.md"
    readme_path = output_dir / "README.md"
    json_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(_build_markdown(plan), encoding="utf-8")
    readme_path.write_text(_build_readme(plan), encoding="utf-8")

    if export:
        export_dir = REPO_ROOT / "results" / "lerobot_datasets" / merged_dataset_name
        export_dir.mkdir(parents=True, exist_ok=True)
        (export_dir / "README.md").write_text(_build_export_readme(export_payload or plan, export_validation_path), encoding="utf-8")
        (export_dir / "meta" / "merged_dataset_plan.json").write_text(
            json.dumps(export_payload or plan, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    if write_manifest_only and not export:
        (output_dir / "merged_dataset_manifest.json").write_text(
            json.dumps(_build_manifest(plan), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return plan, json_path, md_path, readme_path


def run_prepare_so101_merged_dataset(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare a merged dataset plan for object_target_grasp_v1_10demo_set.")
    parser.add_argument("--config-path", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--baseline-path", type=Path, default=DEFAULT_BASELINE_PATH)
    parser.add_argument("--manifest-path", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--smoke-plan-path", type=Path, default=DEFAULT_SMOKE_PLAN_PATH)
    parser.add_argument("--dataset-prep-audit-path", type=Path, default=DEFAULT_DATASET_PREP_AUDIT_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--dry-run", action="store_true", default=False)
    parser.add_argument("--write-manifest-only", action="store_true", default=False)
    parser.add_argument("--export", action="store_true", default=False)
    args = parser.parse_args(argv)

    plan, json_path, md_path, readme_path = generate_so101_merged_dataset_prep(
        config_path=args.config_path,
        baseline_path=args.baseline_path,
        manifest_path=args.manifest_path,
        smoke_plan_path=args.smoke_plan_path,
        dataset_prep_audit_path=args.dataset_prep_audit_path,
        output_dir=args.output_dir,
        dry_run=args.dry_run or (not args.write_manifest_only and not args.export),
        write_manifest_only=args.write_manifest_only,
        export=args.export,
    )
    print(json_path)
    print(md_path)
    print(readme_path)
    if args.dry_run:
        for item in plan["dry_run_checks"]:
            print(item)
    return 0


def _build_source_datasets(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    datasets = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        datasets.append(
            {
                "dataset_repo_id": row.get("dataset_repo_id", ""),
                "dataset_root": row.get("dataset_root", ""),
                "source_run_id": row.get("run_id", ""),
                "source_episode_index": 0,
                "target_label": row.get("target_label", ""),
                "visual_target_grasp_result": row.get("visual_target_grasp_result", ""),
            }
        )
    return datasets


def _build_dry_run_checks(source_rows_by_run: dict[str, dict[str, Any]], ordered_runs: list[str]) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    for run_id in ordered_runs:
        row = source_rows_by_run.get(run_id, {})
        checks.append(
            {
                "run_id": run_id,
                "source_dataset_root_exists": bool(row.get("dataset_exists")),
                "source_episode_0_exists": bool(row.get("dataset_exists") and row.get("meta_exists")),
                "action_observation_state_readable": bool(row.get("action_key_exists") and row.get("observation_state_key_exists")),
                "target_metadata_readable": bool(row.get("target_label") and row.get("visual_target_grasp_result")),
                "merged_episode_index_deterministic": True,
                "train_val_split_preserved": bool(row.get("recommended_split")),
                "generated_path": str(row.get("dataset_root", "")),
            }
        )
    return checks


def _build_manifest(plan: dict[str, Any]) -> dict[str, Any]:
    return {
        "merged_dataset_name": plan["merged_dataset_name"],
        "merged_dataset_repo_id": plan["merged_dataset_repo_id"],
        "merged_dataset_root": plan["merged_dataset_root"],
        "source_runs": plan["source_runs"],
        "episode_index_mapping": plan["episode_index_mapping"],
        "train_runs": plan["train_runs"],
        "val_runs": plan["val_runs"],
        "dry_run_only": plan["dry_run_only"],
    }


def _export_so101_merged_dataset(
    *,
    plan: dict[str, Any],
    source_rows_by_run: dict[str, dict[str, Any]],
    ordered_runs: list[str],
    export_validation_path: Path,
) -> tuple[dict[str, Any], Path]:
    merged_dataset_name = plan["merged_dataset_name"]
    export_dir = REPO_ROOT / "results" / "lerobot_datasets" / merged_dataset_name
    data_dir = export_dir / "data" / "chunk-000"
    episodes_dir = export_dir / "meta" / "episodes" / "chunk-000"
    meta_dir = export_dir / "meta"
    data_dir.mkdir(parents=True, exist_ok=True)
    episodes_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    merged_data_rows: list[dict[str, Any]] = []
    merged_episode_rows: list[dict[str, Any]] = []
    merged_task_rows: list[dict[str, Any]] = []
    source_to_merged_episode_mapping: list[dict[str, Any]] = []
    warnings: list[str] = []
    start_index = 0
    data_schema: pa.Schema | None = None
    episode_schema: pa.Schema | None = None
    task_schema: pa.Schema | None = None

    for merged_episode_index, run_id in enumerate(ordered_runs):
        source_row = source_rows_by_run.get(run_id)
        if not source_row:
            warnings.append(f"missing source row for run_id={run_id}")
            continue
        source_root = Path(source_row["dataset_root"])
        data_table = _read_parquet_table(source_root / "data" / "chunk-000" / "file-000.parquet")
        episode_table = _read_parquet_table(source_root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
        tasks_table = _read_parquet_table(source_root / "meta" / "tasks.parquet")
        if data_schema is None:
            data_schema = data_table.schema
        if episode_schema is None:
            episode_schema = episode_table.schema
        if task_schema is None:
            task_schema = tasks_table.schema
        source_data_rows = data_table.to_pylist()
        source_episode_rows = episode_table.to_pylist()
        source_task_rows = tasks_table.to_pylist()
        if not source_data_rows:
            warnings.append(f"empty source data table for run_id={run_id}")
            continue
        if not source_episode_rows:
            warnings.append(f"empty source episode table for run_id={run_id}")
            continue
        task_text = _extract_task_text(source_task_rows, source_episode_rows, source_row)
        merged_task_index = merged_episode_index

        for local_frame_index, data_row in enumerate(source_data_rows):
            data_row["episode_index"] = merged_episode_index
            if "task_index" in data_row:
                data_row["task_index"] = merged_task_index
            if "index" in data_row:
                data_row["index"] = start_index + local_frame_index
            if "episode" in data_row:
                data_row["episode"] = merged_episode_index
            if "observation.state" in data_row and "observation.environment_state" not in data_row:
                data_row["observation.environment_state"] = copy.deepcopy(data_row["observation.state"])
            merged_data_rows.append(data_row)

        episode_row = source_episode_rows[0]
        episode_row["episode_index"] = merged_episode_index
        episode_row["tasks"] = [task_text]
        episode_row["dataset_from_index"] = start_index
        episode_row["dataset_to_index"] = start_index + len(source_data_rows)
        episode_row["data/chunk_index"] = 0
        episode_row["data/file_index"] = 0
        if "meta/episodes/chunk_index" in episode_row:
            episode_row["meta/episodes/chunk_index"] = 0
        if "meta/episodes/file_index" in episode_row:
            episode_row["meta/episodes/file_index"] = 0
        _copy_episode_stats_prefix(episode_row, "stats/observation.state", "stats/observation.environment_state")
        _update_episode_stat_fields(
            episode_row,
            merged_episode_index=merged_episode_index,
            merged_task_index=merged_task_index,
            start_index=start_index,
            frame_count=len(source_data_rows),
        )
        merged_episode_rows.append(episode_row)
        merged_task_rows.append({"task_index": merged_task_index, "task": task_text})
        source_to_merged_episode_mapping.append(
            {
                "source_run_id": run_id,
                "source_dataset_repo_id": source_row.get("dataset_repo_id", ""),
                "source_dataset_root": source_row.get("dataset_root", ""),
                "source_episode_index": 0,
                "merged_episode_index": merged_episode_index,
                "merged_task_index": merged_task_index,
                "target_label": source_row.get("target_label", ""),
                "visual_target_grasp_result": source_row.get("visual_target_grasp_result", ""),
            }
        )
        start_index += len(source_data_rows)

    if data_schema is None or episode_schema is None or task_schema is None:
        raise RuntimeError("Could not infer merged dataset schemas from source tables.")

    merged_data_table = pa.Table.from_pylist(merged_data_rows)
    merged_episode_table = pa.Table.from_pylist(merged_episode_rows)
    merged_task_table = pa.Table.from_pylist(merged_task_rows)

    data_parquet_path = data_dir / "file-000.parquet"
    episodes_parquet_path = episodes_dir / "file-000.parquet"
    tasks_parquet_path = meta_dir / "tasks.parquet"
    info_json_path = meta_dir / "info.json"
    stats_json_path = meta_dir / "stats.json"

    pq.write_table(merged_data_table, data_parquet_path)
    pq.write_table(merged_episode_table, episodes_parquet_path)
    pq.write_table(merged_task_table, tasks_parquet_path)

    stats_payload = _build_merged_stats_payload(merged_data_table)
    if "observation.state" in stats_payload:
        stats_payload["observation.environment_state"] = copy.deepcopy(stats_payload["observation.state"])
    stats_json_path.write_text(json.dumps(stats_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    source_info = _read_json(Path(source_rows_by_run[ordered_runs[0]]["dataset_root"]) / "meta" / "info.json") if ordered_runs else {}
    info_payload = dict(source_info)
    features = info_payload.get("features")
    if isinstance(features, dict) and "observation.state" in features and "observation.environment_state" not in features:
        features["observation.environment_state"] = copy.deepcopy(features["observation.state"])
    info_payload["repo_id"] = plan["merged_dataset_repo_id"]
    info_payload["total_episodes"] = len(merged_episode_rows)
    info_payload["total_frames"] = int(merged_data_table.num_rows)
    info_payload["total_tasks"] = len(merged_task_rows)
    info_payload["splits"] = {"train": "0:8", "val": "8:10"}
    info_json_path.write_text(json.dumps(info_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    validation_payload = {
        "export_status": "success",
        "exported_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "merged_dataset_root": str(export_dir),
        "merged_data_parquet": str(data_parquet_path),
        "merged_episodes_parquet": str(episodes_parquet_path),
        "merged_tasks_parquet": str(tasks_parquet_path),
        "merged_info_json": str(info_json_path),
        "merged_stats_json": str(stats_json_path),
        "merged_data_parquet_exists": data_parquet_path.exists(),
        "merged_episodes_parquet_exists": episodes_parquet_path.exists(),
        "merged_tasks_parquet_exists": tasks_parquet_path.exists(),
        "merged_info_json_exists": info_json_path.exists(),
        "merged_stats_json_exists": stats_json_path.exists(),
        "data_unique_episode_indices": _unique_count(merged_data_table, "episode_index"),
        "episodes_row_count": int(merged_episode_table.num_rows),
        "episodes_unique_episode_indices": _unique_count(merged_episode_table, "episode_index"),
        "info_total_episodes": int(info_payload.get("total_episodes", 0)),
        "info_total_frames": int(info_payload.get("total_frames", 0)),
        "info_total_tasks": int(info_payload.get("total_tasks", 0)),
        "has_observation_state": bool(isinstance(features, dict) and "observation.state" in features),
        "has_observation_environment_state": bool(
            isinstance(features, dict) and "observation.environment_state" in features
        ),
        "environment_state_copied_from_observation_state": _feature_equal(
            features, "observation.state", "observation.environment_state"
        ),
        "act_state_input_compatible": bool(
            isinstance(features, dict)
            and "observation.state" in features
            and "observation.environment_state" in features
            and _column_equal(merged_data_table, "observation.state", "observation.environment_state")
        ),
        "tasks_readable": True,
        "source_to_merged_episode_mapping": source_to_merged_episode_mapping,
        "warnings_json": json.dumps(warnings, ensure_ascii=False),
        "validation_passed": all(
            [
                data_parquet_path.exists(),
                episodes_parquet_path.exists(),
                tasks_parquet_path.exists(),
                info_json_path.exists(),
                _unique_count(merged_data_table, "episode_index") == 10,
                _unique_count(merged_episode_table, "episode_index") == 10,
                int(info_payload.get("total_episodes", 0)) == 10,
                bool(isinstance(features, dict) and "observation.state" in features),
                bool(isinstance(features, dict) and "observation.environment_state" in features),
                _column_equal(merged_data_table, "observation.state", "observation.environment_state"),
            ]
        ),
    }
    export_validation_path.parent.mkdir(parents=True, exist_ok=True)
    export_validation_path.write_text(json.dumps(validation_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        **plan,
        "export_status": "success",
        "exported_at": validation_payload["exported_at"],
        "exported_data_parquet": str(data_parquet_path),
        "exported_episodes_parquet": str(episodes_parquet_path),
        "exported_tasks_parquet": str(tasks_parquet_path),
        "exported_info_json": str(info_json_path),
        "exported_stats_json": str(stats_json_path),
        "export_validation_json": str(export_validation_path),
        "source_to_merged_episode_mapping": source_to_merged_episode_mapping,
        "warnings_json": json.dumps(warnings, ensure_ascii=False),
    }, export_validation_path


def _build_export_readme(plan: dict[str, Any], export_validation_path: Path) -> str:
    return "\n".join(
        [
            "# merged dataset export",
            "",
            "- この merged dataset は `object_target_grasp_v1_10demo_set` を 10 本の source episode から export した実体です。",
            f"- export_status: `{plan.get('export_status', 'unknown')}`",
            f"- merged_dataset_repo_id: `{plan['merged_dataset_repo_id']}`",
            f"- merged_dataset_root: `{plan['merged_dataset_root']}`",
            f"- exported_data_parquet: `{plan.get('exported_data_parquet', '')}`",
            f"- exported_episodes_parquet: `{plan.get('exported_episodes_parquet', '')}`",
            f"- exported_tasks_parquet: `{plan.get('exported_tasks_parquet', '')}`",
            f"- exported_info_json: `{plan.get('exported_info_json', '')}`",
            f"- exported_stats_json: `{plan.get('exported_stats_json', '')}`",
            f"- validation: `{export_validation_path}`",
            "- source episode 0 を 0..9 に振り直して export しています。",
            "- observation.environment_state を observation.state のコピーとして追加しています。",
            "- tasks.parquet は 10 tasks として remap しています。",
            "- stats.json は merged data parquet から再計算しています。",
            "- 実機は動かしません。",
            "- full training ではありません。",
            "",
        ]
    )


def _read_parquet_table(path: Path) -> pa.Table:
    if not path.exists():
        raise FileNotFoundError(path)
    return pq.read_table(path)


def _extract_task_text(
    task_rows: list[dict[str, Any]],
    episode_rows: list[dict[str, Any]],
    source_row: dict[str, Any],
) -> str:
    for row in task_rows:
        if isinstance(row, dict) and row.get("task"):
            return str(row["task"])
    for row in episode_rows:
        if isinstance(row, dict):
            tasks = row.get("tasks")
            if isinstance(tasks, list) and tasks:
                return str(tasks[0])
    return str(source_row.get("task_instruction", ""))


def _update_episode_stat_fields(
    episode_row: dict[str, Any],
    *,
    merged_episode_index: int,
    merged_task_index: int,
    start_index: int,
    frame_count: int,
) -> None:
    _set_constant_stats(episode_row, "stats/episode_index", merged_episode_index, frame_count)
    _set_constant_stats(episode_row, "stats/task_index", merged_task_index, frame_count)
    _shift_stats(episode_row, "stats/index", start_index, frame_count)


def _copy_episode_stats_prefix(episode_row: dict[str, Any], source_prefix: str, target_prefix: str) -> None:
    for suffix in ("min", "max", "mean", "std", "count", "q01", "q10", "q50", "q90", "q99"):
        source_key = f"{source_prefix}/{suffix}"
        target_key = f"{target_prefix}/{suffix}"
        if source_key in episode_row and target_key not in episode_row:
            episode_row[target_key] = copy.deepcopy(episode_row[source_key])


def _set_constant_stats(row: dict[str, Any], prefix: str, value: int, count: int) -> None:
    for suffix in ("min", "max", "mean", "q01", "q10", "q50", "q90", "q99"):
        key = f"{prefix}/{suffix}"
        if key in row:
            row[key] = [value]
    count_key = f"{prefix}/count"
    if count_key in row:
        row[count_key] = [count]
    std_key = f"{prefix}/std"
    if std_key in row:
        row[std_key] = [0.0]


def _shift_stats(row: dict[str, Any], prefix: str, offset: int, count: int) -> None:
    source_min = row.get(f"{prefix}/min")
    source_max = row.get(f"{prefix}/max")
    source_mean = row.get(f"{prefix}/mean")
    source_std = row.get(f"{prefix}/std")
    source_qs = {suffix: row.get(f"{prefix}/{suffix}") for suffix in ("q01", "q10", "q50", "q90", "q99")}

    if source_min is not None:
        row[f"{prefix}/min"] = _shift_numeric_sequence(source_min, offset)
    if source_max is not None:
        row[f"{prefix}/max"] = _shift_numeric_sequence(source_max, offset)
    if source_mean is not None:
        row[f"{prefix}/mean"] = _shift_numeric_sequence(source_mean, offset)
    if source_std is not None:
        row[f"{prefix}/std"] = list(source_std) if isinstance(source_std, list) else [source_std]
    if f"{prefix}/count" in row:
        row[f"{prefix}/count"] = [count]
    for suffix, values in source_qs.items():
        if values is not None:
            row[f"{prefix}/{suffix}"] = _shift_numeric_sequence(values, offset)


def _shift_numeric_sequence(values: Any, offset: int) -> list[Any]:
    if isinstance(values, list):
        return [value + offset for value in values]
    return [values + offset]


def _unique_count(table: pa.Table, column_name: str) -> int:
    if column_name not in table.column_names:
        return 0
    values = table[column_name].to_pylist()
    return len({int(value) for value in values if value is not None})


def _feature_equal(features: dict[str, Any] | None, source_key: str, target_key: str) -> bool:
    if not isinstance(features, dict):
        return False
    if source_key not in features or target_key not in features:
        return False
    return json.dumps(features[source_key], sort_keys=True, ensure_ascii=False) == json.dumps(
        features[target_key], sort_keys=True, ensure_ascii=False
    )


def _column_equal(table: pa.Table, left: str, right: str) -> bool:
    if left not in table.column_names or right not in table.column_names:
        return False
    return table.column(left).to_pylist() == table.column(right).to_pylist()


def _build_merged_stats_payload(table: pa.Table) -> dict[str, dict[str, list[Any]]]:
    stats: dict[str, dict[str, list[Any]]] = {}
    for column_name in ("action", "observation.state"):
        if column_name not in table.column_names:
            continue
        arr = np.asarray(table[column_name].to_pylist(), dtype=np.float32)
        stats[column_name] = _array_stats(arr)
    for column_name in ("timestamp", "frame_index", "episode_index", "index", "task_index"):
        if column_name not in table.column_names:
            continue
        arr = np.asarray(table[column_name].to_pylist(), dtype=np.float64)
        stats[column_name] = _scalar_stats(arr)
    return stats


def _array_stats(arr: np.ndarray) -> dict[str, list[Any]]:
    return {
        "min": arr.min(axis=0).tolist(),
        "max": arr.max(axis=0).tolist(),
        "mean": arr.mean(axis=0).tolist(),
        "std": arr.std(axis=0).tolist(),
        "count": [int(arr.shape[0])],
        "q01": np.quantile(arr, 0.01, axis=0).tolist(),
        "q10": np.quantile(arr, 0.10, axis=0).tolist(),
        "q50": np.quantile(arr, 0.50, axis=0).tolist(),
        "q90": np.quantile(arr, 0.90, axis=0).tolist(),
        "q99": np.quantile(arr, 0.99, axis=0).tolist(),
    }


def _scalar_stats(arr: np.ndarray) -> dict[str, list[Any]]:
    arr = arr.reshape(-1)
    return {
        "min": [float(arr.min()) if arr.dtype.kind == "f" else int(arr.min())],
        "max": [float(arr.max()) if arr.dtype.kind == "f" else int(arr.max())],
        "mean": [float(arr.mean())],
        "std": [float(arr.std())],
        "count": [int(arr.shape[0])],
        "q01": [float(np.quantile(arr, 0.01))],
        "q10": [float(np.quantile(arr, 0.10))],
        "q50": [float(np.quantile(arr, 0.50))],
        "q90": [float(np.quantile(arr, 0.90))],
        "q99": [float(np.quantile(arr, 0.99))],
    }


def _build_markdown(plan: dict[str, Any]) -> str:
    lines = [
        f"# {plan['plan_name']}",
        "",
        "このファイルは merged dataset preparation の dry-run メモです。実機は動かしませんし、full training でもありません。",
        "",
        "## Summary",
        f"- set_name: `{plan['set_name']}`",
        f"- merged_dataset_name: `{plan['merged_dataset_name']}`",
        f"- merged_dataset_repo_id: `{plan['merged_dataset_repo_id']}`",
        f"- merged_dataset_root: `{plan['merged_dataset_root']}`",
        f"- push_to_hub: `{plan['push_to_hub']}`",
        f"- train_count: {plan['train_count']}",
        f"- val_count: {plan['val_count']}",
        f"- target_balance: `{json.dumps(plan['target_balance'], ensure_ascii=False)}`",
        "",
        "## Episode Index Mapping",
    ]
    for mapping in plan["episode_index_mapping"]:
        lines.append(
            f"- merged_episode_index={mapping['merged_episode_index']} / source_run_id={mapping['source_run_id']} / split={mapping['split']} / target_label={mapping['target_label']}"
        )
    lines.extend(
        [
            "",
            "## Camera Warning",
            f"- {plan['known_warnings'][-1] if plan['known_warnings'] else ''}",
            "",
            "## Dry Run Checks",
        ]
    )
    for check in plan["dry_run_checks"]:
        lines.append(
            f"- `{check['run_id']}` -> source_dataset_root_exists={check['source_dataset_root_exists']}, source_episode_0_exists={check['source_episode_0_exists']}, action_observation_state_readable={check['action_observation_state_readable']}"
        )
    lines.extend(
        [
            "",
            plan["not_training_statement"],
            plan["not_hardware_statement"],
        ]
    )
    return "\n".join(lines) + "\n"


def _build_readme(plan: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# merged dataset preparation",
            "",
            "- この merged dataset preparation の目的: `object_target_grasp_v1_10demo_set` を 1 つの merged dataset として扱う準備を dry-run で確認することです。",
            "- source 10 demos: `replay-object-target-grasp-pen-163116-multicam-frac-safe-1` など 10 本です。",
            f"- merged dataset name / repo id / root: `{plan['merged_dataset_name']}` / `{plan['merged_dataset_repo_id']}` / `{plan['merged_dataset_root']}`",
            "- episode index mapping: `merged_episode_index` を 0..9 で deterministic に振っています。",
            "- observation.environment_state は observation.state のコピーとして含まれます。",
            f"- train / val split: {plan['train_count']} / {plan['val_count']}",
            f"- target balance: `{json.dumps(plan['target_balance'], ensure_ascii=False)}`",
            "- metadata carryover policy: target metadata と source identifier を保持します。",
            "- camera warning: camera key は wrapper artifact 側で確認されており、dataset key としては不確かです。",
            "- dry-run の使い方: `uv run scripts/prepare_so101_merged_dataset.py --dry-run`",
            "- full training ではありません。",
            "- 実機を動かしません。",
            "",
        ]
    )


def _default_required_keys() -> dict[str, Any]:
    return {
        "action": ["action"],
        "observation.state": ["observation.state"],
        "task_instruction": ["task_instruction", "target_instruction"],
        "target_metadata": [
            "target_label",
            "distractor_labels_json",
            "multi_object_scene",
            "wrong_object_evaluation",
            "visual_target_grasp_result",
            "target_grasp_quality_note",
        ],
        "camera": ["wrist", "overhead"],
    }


def _camera_warning(config_payload: dict[str, Any]) -> str:
    camera_mapping = config_payload.get("camera_mapping", {})
    if isinstance(camera_mapping, dict):
        wrist = camera_mapping.get("wrist", "")
        overhead = camera_mapping.get("overhead", "")
        return (
            "camera key is wrapper-artifact-oriented; "
            f"wrist={wrist or 'wrapper_artifact_only'}; overhead={overhead or 'wrapper_artifact_only'}; "
            "ACT smoke training may need state/action-only processing if dataset image keys are unavailable."
        )
    return "camera mapping is wrapper-artifact-oriented; dataset image keys are not guaranteed."


def _merge_unique_lists(*lists: Any) -> list[Any]:
    values: list[Any] = []
    for item in lists:
        if isinstance(item, list):
            values.extend(item)
    seen: set[str] = set()
    unique: list[Any] = []
    for value in values:
        key = json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value, (dict, list)) else str(value)
        if key in seen:
            continue
        seen.add(key)
        unique.append(value)
    return unique


def _read_json(path: Path) -> dict[str, Any] | list[Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _ensure_smoke_plan_ready(*, output_dir: Path) -> tuple[dict[str, Any], Path, Path, Path]:
    from lerobot.research.so101_act_smoke_train import generate_so101_act_smoke_train_plan

    return generate_so101_act_smoke_train_plan(output_dir=output_dir)
