from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BASELINE_PATH = REPO_ROOT / "configs" / "so101_lab" / "baselines" / "object_target_grasp_v1_10demo_set.json"
DEFAULT_MANIFEST_PATH = REPO_ROOT / "configs" / "so101_lab" / "training_manifests" / "object_target_grasp_v1_10demo_manifest.json"
DEFAULT_RESULTS_ROOT = REPO_ROOT / "results" / "so101_lab"
DEFAULT_OUTPUT_DIR = DEFAULT_RESULTS_ROOT / "act_dataset_prep_audit"
ACT_DATASET_PREP_OUTPUT_DIR = DEFAULT_OUTPUT_DIR

REQUIRED_CAMERA_KEYS = ("wrist", "overhead")
CANONICAL_ACTION_KEYS = (
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
)

AUDIT_COLUMNS = (
    "run_id",
    "dataset_repo_id",
    "dataset_root",
    "dataset_exists",
    "meta_exists",
    "data_exists",
    "episode_count",
    "fps",
    "robot_type",
    "task_type",
    "task_instruction",
    "target_label",
    "distractor_labels_json",
    "visual_target_grasp_result",
    "quality_note",
    "observation_state_key_exists",
    "action_key_exists",
    "camera_keys_json",
    "required_camera_keys_present",
    "action_dim",
    "state_dim",
    "act_ready_status",
    "blocking_issues_json",
    "warnings_json",
    "recommended_split",
)


def generate_so101_act_dataset_prep_audit(
    *,
    baseline_path: str | Path = DEFAULT_BASELINE_PATH,
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> tuple[list[dict[str, Any]], Path, Path, Path]:
    baseline_path = Path(baseline_path)
    manifest_path = Path(manifest_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    baseline_payload = _read_json(baseline_path) or {}
    manifest_payload = _read_json(manifest_path) or {}
    episodes = [episode for episode in baseline_payload.get("episodes", []) if isinstance(episode, dict)]
    val_run_ids = set(
        run_id
        for run_id in _as_str_list(
            (manifest_payload.get("train_val_split_recommendation") or {}).get("val_runs", [])
        )
        if run_id
    )
    if not val_run_ids:
        val_run_ids = set(
            run_id
            for run_id in _as_str_list(
                (baseline_payload.get("train_val_split_recommendation") or {}).get("val_runs", [])
            )
            if run_id
        )

    rows = [_build_run_row(episode, val_run_ids=val_run_ids) for episode in episodes]

    summary = _build_summary(rows, baseline_payload=baseline_payload, manifest_payload=manifest_payload)
    csv_path = output_dir / "object_target_grasp_v1_10demo_act_dataset_prep_audit.csv"
    json_path = output_dir / "object_target_grasp_v1_10demo_act_dataset_prep_audit.json"
    readme_path = output_dir / "README.md"

    _write_csv(csv_path, rows)
    json_path.write_text(
        json.dumps(
            {
                "summary": summary,
                "public_pretraining_sources": manifest_payload.get("public_pretraining_sources", []),
                "rows": rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    readme_path.write_text(_build_readme(summary, rows, manifest_payload), encoding="utf-8")
    return rows, csv_path, json_path, readme_path


def run_audit_so101_act_dataset_prep(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Dry-run audit for the SO101 object_target_grasp ACT dataset prep.")
    parser.add_argument("--baseline-path", type=Path, default=DEFAULT_BASELINE_PATH)
    parser.add_argument("--manifest-path", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)

    _, csv_path, json_path, readme_path = generate_so101_act_dataset_prep_audit(
        baseline_path=args.baseline_path,
        manifest_path=args.manifest_path,
        output_dir=args.output_dir,
    )
    print(csv_path)
    print(json_path)
    print(readme_path)
    return 0


def _build_run_row(episode: dict[str, Any], *, val_run_ids: set[str]) -> dict[str, Any]:
    dataset_root = str(episode.get("dataset_root", ""))
    wrapper_output_dir = Path(str(episode.get("wrapper_output_dir", "")))
    summary_payload = _read_json(wrapper_output_dir / "logs" / "summary.json") or {}
    episode_metadata_payload = _read_json(wrapper_output_dir / "logs" / "episode_metadata.json") or {}
    dataset_meta = _load_dataset_meta(Path(dataset_root))

    camera_keys = _camera_keys_from_summary(summary_payload, episode_metadata_payload)
    required_camera_keys_present = all(key in camera_keys for key in REQUIRED_CAMERA_KEYS)
    has_release_drop_note = "release/drop" in _coalesce_str(
        summary_payload.get("target_grasp_quality_note"),
        episode_metadata_payload.get("target_grasp_quality_note"),
        episode.get("note", ""),
    ).lower()
    corrected_target_label = _coalesce_str(
        summary_payload.get("target_label"),
        episode_metadata_payload.get("target_label"),
        episode.get("target_label", ""),
    )
    warnings: list[str] = []
    if "eraser" in dataset_root and corrected_target_label == "white_box":
        warnings.append("dataset_repo_id contains eraser but target_label is corrected to white_box")
    if has_release_drop_note:
        warnings.append("episode ends with release/drop note, but it remains a successful grasp demo")

    blocking_issues: list[str] = []
    if not dataset_meta["dataset_exists"]:
        blocking_issues.append("dataset root is missing")
    if not dataset_meta["meta_exists"]:
        blocking_issues.append("meta/info.json is missing")
    if not dataset_meta["data_exists"]:
        blocking_issues.append("data parquet is missing")
    if not dataset_meta["action_key_exists"]:
        blocking_issues.append("action feature is missing")
    if not dataset_meta["observation_state_key_exists"]:
        blocking_issues.append("observation.state feature is missing")
    if not camera_keys:
        blocking_issues.append("camera keys could not be confirmed")
    if not required_camera_keys_present:
        blocking_issues.append("wrist/overhead camera keys are incomplete")
    if not _coalesce_bool(
        summary_payload.get("target_condition_enabled"),
        episode_metadata_payload.get("target_condition_enabled"),
        episode.get("target_condition_enabled", False),
    ):
        blocking_issues.append("target_condition_enabled is false or missing")

    quality_note = _coalesce_str(
        summary_payload.get("target_grasp_quality_note"),
        episode_metadata_payload.get("target_grasp_quality_note"),
        episode.get("note", ""),
    )
    target_label = _coalesce_str(
        summary_payload.get("target_label"),
        episode_metadata_payload.get("target_label"),
        episode.get("target_label", ""),
    )
    distractor_labels = _coalesce_list(
        summary_payload.get("distractor_labels_json"),
        episode_metadata_payload.get("distractor_labels_json"),
        episode.get("distractor_labels_json", ""),
    )
    visual_result = _coalesce_str(
        summary_payload.get("visual_target_grasp_result"),
        episode_metadata_payload.get("visual_target_grasp_result"),
        episode.get("visual_target_grasp_result", ""),
    )

    act_ready_status = "blocked" if blocking_issues else ("ready_with_warnings" if warnings else "ready")
    recommended_split = "val" if str(episode.get("wrapper_run_id", "")) in val_run_ids else "train"

    return {
        "run_id": str(episode.get("wrapper_run_id", "")),
        "dataset_repo_id": str(episode.get("dataset_repo_id", "")),
        "dataset_root": dataset_root,
        "dataset_exists": dataset_meta["dataset_exists"],
        "meta_exists": dataset_meta["meta_exists"],
        "data_exists": dataset_meta["data_exists"],
        "episode_count": dataset_meta["episode_count"],
        "fps": dataset_meta["fps"],
        "robot_type": dataset_meta["robot_type"],
        "task_type": _coalesce_str(
            episode.get("task_type"),
            summary_payload.get("task_type"),
            episode_metadata_payload.get("task_type"),
            baseline_task_type(),
            "object_target_grasp",
        ),
        "task_instruction": _coalesce_str(
            episode.get("task_instruction"),
            summary_payload.get("task_instruction"),
            episode_metadata_payload.get("task_instruction"),
            "",
        ),
        "target_label": target_label,
        "distractor_labels_json": _json_dumps_list(distractor_labels),
        "visual_target_grasp_result": visual_result,
        "quality_note": quality_note,
        "observation_state_key_exists": dataset_meta["observation_state_key_exists"],
        "action_key_exists": dataset_meta["action_key_exists"],
        "camera_keys_json": _json_dumps_list(camera_keys),
        "required_camera_keys_present": required_camera_keys_present,
        "action_dim": dataset_meta["action_dim"],
        "state_dim": dataset_meta["state_dim"],
        "act_ready_status": act_ready_status,
        "blocking_issues_json": _json_dumps_list(blocking_issues),
        "warnings_json": _json_dumps_list(warnings),
        "recommended_split": recommended_split,
    }


def _build_summary(
    rows: list[dict[str, Any]],
    *,
    baseline_payload: dict[str, Any],
    manifest_payload: dict[str, Any],
) -> dict[str, Any]:
    total_demos = len(rows)
    pen_count = sum(1 for row in rows if row["target_label"] == "pen")
    white_box_count = sum(1 for row in rows if row["target_label"] == "white_box")
    target_lift_success_count = sum(1 for row in rows if row["visual_target_grasp_result"] == "target_lift_success")
    release_drop_at_end_count = sum(1 for row in rows if "release/drop" in row["quality_note"].lower())
    train_rows = [row for row in rows if row["recommended_split"] == "train"]
    val_rows = [row for row in rows if row["recommended_split"] == "val"]
    ready_count = sum(1 for row in rows if row["act_ready_status"] == "ready")
    ready_with_warnings_count = sum(1 for row in rows if row["act_ready_status"] == "ready_with_warnings")
    blocked_count = sum(1 for row in rows if row["act_ready_status"] == "blocked")

    return {
        "audit_name": "object_target_grasp_v1_10demo_act_dataset_prep",
        "purpose": "dry-run audit for ACT dataset preparation before training",
        "baseline_id": baseline_payload.get("set_id", "object_target_grasp_v1_10demo_set"),
        "baseline_path": str(DEFAULT_BASELINE_PATH),
        "manifest_path": str(DEFAULT_MANIFEST_PATH),
        "total_demos": total_demos,
        "pen_count": pen_count,
        "white_box_count": white_box_count,
        "target_lift_success_count": target_lift_success_count,
        "release_drop_at_end_count": release_drop_at_end_count,
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "train_target_balance_json": _json_dumps_dict(_target_balance(train_rows)),
        "val_target_balance_json": _json_dumps_dict(_target_balance(val_rows)),
        "act_ready_status_counts_json": _json_dumps_dict(
            {
                "ready": ready_count,
                "ready_with_warnings": ready_with_warnings_count,
                "blocked": blocked_count,
            }
        ),
        "required_mapping": {
            "action_keys": list(CANONICAL_ACTION_KEYS),
            "observation_state_keys": list(CANONICAL_ACTION_KEYS),
            "camera_keys": list(REQUIRED_CAMERA_KEYS),
            "task_instruction": "baseline task_instruction is used as-is",
            "target_condition": "target_condition metadata is required for object_target_grasp",
            "split": "balanced_by_target_label",
        },
    }


def _build_readme(summary: dict[str, Any], rows: list[dict[str, Any]], manifest_payload: dict[str, Any]) -> str:
    public_sources = manifest_payload.get("public_pretraining_sources", [])
    lines = [
        "# object_target_grasp_v1_10demo_set ACT dataset prep audit",
        "",
        "この audit は ACT training の前段で行う dry-run です。学習は実行せず、dataset path / action key / observation key / camera key / target metadata / split を静的に確認します。",
        "",
        "## Summary",
        f"- output_dir: `{DEFAULT_OUTPUT_DIR}`",
        f"- total_demos: {summary['total_demos']}",
        f"- pen_count: {summary['pen_count']}",
        f"- white_box_count: {summary['white_box_count']}",
        f"- target_lift_success_count: {summary['target_lift_success_count']}",
        f"- release_drop_at_end_count: {summary['release_drop_at_end_count']}",
        f"- train_count: {summary['train_count']}",
        f"- val_count: {summary['val_count']}",
        f"- train_target_balance_json: `{summary['train_target_balance_json']}`",
        f"- val_target_balance_json: `{summary['val_target_balance_json']}`",
        "",
        "## Public Pretraining Sources",
    ]
    for source in public_sources:
        lines.append(
            f"- `{source.get('dataset_id', '')}`: {source.get('role', '')} / use_for_target_conditioned_eval={source.get('use_for_target_conditioned_eval', False)}"
        )
    lines.extend(
        [
            "",
            "## Split",
        ]
    )
    for row in rows:
        lines.append(
            f"- `{row['run_id']}` -> `{row['recommended_split']}` / `{row['target_label']}` / `{row['act_ready_status']}`"
        )
    lines.extend(
        [
            "",
            "## Notes",
            "- `bursomi/so101_grasp_dataset` は motion prior pretraining source として扱い、target-conditioned eval には使いません。",
            "- `lerobot/svla_so101_pickplace` は secondary pick-place reference として扱い、target-conditioned eval には使いません。",
            "- `object_target_grasp_v1_10demo_set` は ACT training 前にこの audit で確認する固定 self demo set です。",
            "- `required_mapping` では action / observation.state / camera / task instruction / target metadata / split の最小構成を確認します。",
        ]
    )
    return "\n".join(lines) + "\n"


def _load_dataset_meta(dataset_root: Path) -> dict[str, Any]:
    info_path = dataset_root / "meta" / "info.json"
    payload = _read_json(info_path) or {}
    features = payload.get("features", {}) if isinstance(payload.get("features"), dict) else {}
    action_feature = features.get("action") if isinstance(features.get("action"), dict) else {}
    state_feature = features.get("observation.state") if isinstance(features.get("observation.state"), dict) else {}
    action_names = _feature_names(action_feature)
    state_names = _feature_names(state_feature)
    data_dir = dataset_root / "data"
    has_data_file = data_dir.exists() and any(data_dir.rglob("*.parquet"))
    return {
        "dataset_exists": dataset_root.exists(),
        "meta_exists": info_path.exists(),
        "data_exists": has_data_file,
        "episode_count": int(payload.get("total_episodes", 0)) if payload else 0,
        "fps": int(payload.get("fps", 0)) if payload.get("fps") is not None else "",
        "robot_type": str(payload.get("robot_type", "")),
        "action_key_exists": bool(action_feature),
        "observation_state_key_exists": bool(state_feature),
        "action_dim": _feature_dim(action_feature),
        "state_dim": _feature_dim(state_feature),
    }


def _feature_names(feature: dict[str, Any]) -> list[str]:
    names = feature.get("names")
    if isinstance(names, list):
        return [str(name) for name in names if str(name)]
    return []


def _feature_dim(feature: dict[str, Any]) -> int | str:
    shape = feature.get("shape")
    if isinstance(shape, list) and shape and isinstance(shape[0], int):
        return int(shape[0])
    names = _feature_names(feature)
    return len(names) if names else ""


def _camera_keys_from_summary(summary_payload: dict[str, Any], episode_metadata_payload: dict[str, Any]) -> list[str]:
    for payload in (summary_payload, episode_metadata_payload):
        raw = payload.get("camera_roles_json", "")
        if isinstance(raw, str) and raw.strip():
            parsed = _read_json_text(raw)
            if isinstance(parsed, dict):
                return sorted(str(key) for key in parsed.keys())
    return []


def baseline_task_type() -> str:
    payload = _read_json(DEFAULT_BASELINE_PATH) or {}
    return str(payload.get("task_type", "object_target_grasp"))


def _target_balance(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(str(row["target_label"]) for row in rows if row["target_label"])
    return {"pen": counts.get("pen", 0), "white_box": counts.get("white_box", 0)}


def _json_dumps_list(values: list[Any]) -> str:
    return json.dumps(values, ensure_ascii=False)


def _json_dumps_dict(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _coalesce_str(*values: Any) -> str:
    for value in values:
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, (int, float)) and value != 0:
            return str(value)
    return ""


def _coalesce_bool(*values: Any) -> bool:
    for value in values:
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.strip():
            lowered = value.strip().lower()
            if lowered in {"true", "1", "yes"}:
                return True
            if lowered in {"false", "0", "no"}:
                return False
    return False


def _coalesce_list(*values: Any) -> list[str]:
    for value in values:
        if isinstance(value, list):
            return [str(item) for item in value if str(item)]
        if isinstance(value, str) and value.strip():
            parsed = _read_json_text(value)
            if isinstance(parsed, list):
                return [str(item) for item in parsed if str(item)]
    return []


def _as_str_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value if str(item)]
    if isinstance(value, tuple):
        return [str(item) for item in value if str(item)]
    if isinstance(value, str) and value.strip():
        parsed = _read_json_text(value)
        if isinstance(parsed, list):
            return [str(item) for item in parsed if str(item)]
        return [value.strip()]
    return []


def _read_json(path: Path) -> dict[str, Any] | list[Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _read_json_text(raw: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=AUDIT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
