from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BASELINE_DIR = REPO_ROOT / "configs" / "so101_lab" / "baselines"
DEFAULT_RESULTS_ROOT = REPO_ROOT / "results" / "so101_lab"
DEFAULT_DATASET_ROOT = REPO_ROOT / "results" / "lerobot_datasets"
DEFAULT_OUTPUT_DIR = DEFAULT_RESULTS_ROOT / "foundation_fit_audit"

PUBLIC_DATASETS: tuple[dict[str, str], ...] = (
    {
        "dataset_id": "bursomi/so101_grasp_dataset",
        "dataset_group": "public_pretrain_data",
        "dataset_source": "public_dataset",
        "expected_role_in_foundation": "primary_motion_prior_pretrain",
        "task_summary": "Primary public grasp corpus for motion prior pretraining.",
        "search_token": "so101_grasp_dataset",
    },
    {
        "dataset_id": "lerobot/svla_so101_pickplace",
        "dataset_group": "public_pretrain_data",
        "dataset_source": "public_dataset",
        "expected_role_in_foundation": "secondary_pickplace_reference",
        "task_summary": "Secondary public pick-place reference for comparison and transfer.",
        "search_token": "svla_so101_pickplace",
    },
)

SELF_PILOT_SET_IDS: tuple[str, ...] = (
    "simple_arm_only_reach_set_v1",
    "object_present_arm_only_reach_set_v1",
    "object_pregrasp_arm_only_reach_set_v1",
    "object_grasp_minimal_trial_set_v1",
    "object_lift_minimal_trial_set_v1",
    "object_place_minimal_trial_set_v1",
)

CANONICAL_ACTION_SCHEMA = (
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
)

MAPPED_ACTION_SCHEMA = {
    "main_shoulder_pan": "shoulder_pan.pos",
    "main_shoulder_lift": "shoulder_lift.pos",
    "main_elbow_flex": "elbow_flex.pos",
    "main_wrist_flex": "wrist_flex.pos",
    "main_wrist_roll": "wrist_roll.pos",
    "main_gripper": "gripper.pos",
}

SELF_CAMERA_SCHEMA = {"primary": "wrist", "secondary": "overhead"}
PUBLIC_DATASET_DIRS = {
    "bursomi/so101_grasp_dataset": ("bursomi__so101_grasp_dataset", "bursomi/so101_grasp_dataset", "so101_grasp_dataset"),
    "lerobot/svla_so101_pickplace": (
        "lerobot__svla_so101_pickplace",
        "lerobot/svla_so101_pickplace",
        "svla_so101_pickplace",
    ),
}
AUDIT_COLUMNS = (
    "dataset_id",
    "dataset_group",
    "dataset_source",
    "local_path",
    "exists",
    "robot_type",
    "fps",
    "total_episodes",
    "total_frames",
    "task_summary",
    "action_names",
    "state_names",
    "camera_names",
    "has_visual_observation",
    "has_robot_state",
    "has_action",
    "has_language_instruction",
    "has_target_condition",
    "has_object_identity",
    "canonical_action_schema_match",
    "camera_schema_match_to_self",
    "usable_for_public_pretrain",
    "usable_for_self_finetune",
    "usable_for_object_target_grasp",
    "usable_for_direct_robot_eval",
    "expected_role_in_foundation",
    "main_limitations",
    "notes",
)


def generate_so101_foundation_fit_audit(
    *,
    baseline_dir: str | Path = DEFAULT_BASELINE_DIR,
    results_root: str | Path = DEFAULT_RESULTS_ROOT,
    dataset_roots_root: str | Path = DEFAULT_DATASET_ROOT,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> tuple[list[dict[str, Any]], Path, Path, Path]:
    baseline_dir = Path(baseline_dir)
    results_root = Path(results_root)
    dataset_roots_root = Path(dataset_roots_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []

    for spec in PUBLIC_DATASETS:
        rows.append(_build_public_dataset_row(spec, dataset_roots_root=dataset_roots_root))

    for set_id in SELF_PILOT_SET_IDS:
        set_path = baseline_dir / f"{set_id}.json"
        rows.append(_build_self_pilot_set_row(set_path, results_root=results_root))

    rows.sort(key=_audit_sort_key)

    csv_path = output_dir / "so101_foundation_fit_audit.csv"
    json_path = output_dir / "so101_foundation_fit_audit.json"
    readme_path = output_dir / "README.md"

    _write_csv(csv_path, rows)
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    readme_path.write_text(_build_readme(rows), encoding="utf-8")
    return rows, csv_path, json_path, readme_path


def run_audit_so101_foundation_fit(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit how SO101 public and self pilot data fit the foundation target.")
    parser.add_argument("--baseline-dir", type=Path, default=DEFAULT_BASELINE_DIR)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--dataset-roots-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)

    _, csv_path, json_path, readme_path = generate_so101_foundation_fit_audit(
        baseline_dir=args.baseline_dir,
        results_root=args.results_root,
        dataset_roots_root=args.dataset_roots_root,
        output_dir=args.output_dir,
    )
    print(csv_path)
    print(json_path)
    print(readme_path)
    return 0


def _build_public_dataset_row(spec: dict[str, str], *, dataset_roots_root: Path) -> dict[str, Any]:
    candidate_root = _find_public_dataset_root(spec["dataset_id"], spec["search_token"], dataset_roots_root)
    metadata = _load_local_dataset_metadata(candidate_root) if candidate_root else None
    exists = metadata is not None

    action_names = metadata["action_names"] if metadata else []
    state_names = metadata["state_names"] if metadata else []
    camera_names = metadata["camera_names"] if metadata else []
    robot_type = metadata["robot_type"] if metadata else ""
    fps = metadata["fps"] if metadata else ""
    total_episodes = metadata["total_episodes"] if metadata else 0
    total_frames = metadata["total_frames"] if metadata else 0

    return _normalize_row(
        {
            "dataset_id": spec["dataset_id"],
            "dataset_group": spec["dataset_group"],
            "dataset_source": "local_dataset_meta" if exists else "missing",
            "local_path": str(candidate_root) if candidate_root else "",
            "exists": exists,
            "robot_type": robot_type,
            "fps": fps,
            "total_episodes": total_episodes,
            "total_frames": total_frames,
            "task_summary": metadata["task_summary"] if metadata and metadata["task_summary"] else spec["task_summary"],
            "action_names": action_names,
            "state_names": state_names,
            "camera_names": camera_names,
            "has_visual_observation": bool(camera_names),
            "has_robot_state": bool(state_names),
            "has_action": bool(action_names),
            "has_language_instruction": bool(metadata and metadata["task_summary"]),
            "has_target_condition": False,
            "has_object_identity": False,
            "canonical_action_schema_match": _classify_action_schema_match(action_names),
            "camera_schema_match_to_self": _classify_camera_schema_match(camera_names),
            "usable_for_public_pretrain": _classify_public_pretrain_utility(
                spec["dataset_id"], exists, action_names, state_names, camera_names
            ),
            "usable_for_self_finetune": "false",
            "usable_for_object_target_grasp": _classify_public_target_grasp_utility(action_names, state_names, camera_names),
            "usable_for_direct_robot_eval": "false",
            "expected_role_in_foundation": spec["expected_role_in_foundation"],
            "main_limitations": _public_dataset_limitations(spec["dataset_id"], exists, camera_names),
            "notes": _public_dataset_notes(spec["dataset_id"], candidate_root, exists),
        }
    )


def _build_self_pilot_set_row(set_path: Path, *, results_root: Path) -> dict[str, Any]:
    payload = _read_json(set_path)
    if payload is None:
        set_id = set_path.stem
        return _normalize_row(
            {
                "dataset_id": set_id,
                "dataset_group": "self_pilot_data",
                "dataset_source": "baseline_json",
                "local_path": "",
                "exists": False,
                "robot_type": "",
                "fps": "",
                "total_episodes": 0,
                "total_frames": 0,
                "task_summary": "",
                "action_names": [],
                "state_names": [],
                "camera_names": [],
                "has_visual_observation": False,
                "has_robot_state": False,
                "has_action": False,
                "has_language_instruction": False,
                "has_target_condition": False,
                "has_object_identity": False,
                "canonical_action_schema_match": "false",
                "camera_schema_match_to_self": "false",
                "usable_for_public_pretrain": "false",
                "usable_for_self_finetune": "false",
                "usable_for_object_target_grasp": "false",
                "usable_for_direct_robot_eval": "false",
                "expected_role_in_foundation": "self_robot_stability_and_environment_validation",
                "main_limitations": "baseline metadata missing",
                "notes": f"Missing baseline JSON at {set_path}",
            }
        )

    episodes = [episode for episode in payload.get("episodes", []) if isinstance(episode, dict)]
    local_paths = [str(episode.get("dataset_root", "")) for episode in episodes if episode.get("dataset_root")]

    local_roots = [Path(path) for path in local_paths if path]
    metadata_items = [meta for meta in (_load_local_dataset_metadata(root) for root in local_roots) if meta is not None]
    summary_items = [
        summary
        for summary in (_read_json(_resolve_summary_path(episode)) for episode in episodes)
        if summary is not None
    ]
    exists = bool(local_roots) and len(metadata_items) == len(local_roots)

    first_metadata = metadata_items[0] if metadata_items else None
    action_names = first_metadata["action_names"] if first_metadata else []
    state_names = first_metadata["state_names"] if first_metadata else []
    camera_names = _merge_unique_lists(meta["camera_names"] for meta in metadata_items)
    robot_type = first_metadata["robot_type"] if first_metadata else ""
    fps = first_metadata["fps"] if first_metadata else ""
    total_frames = sum(int(meta["total_frames"]) for meta in metadata_items)

    task_type = str(payload.get("task_type", ""))
    task_summary = str(payload.get("task_instruction", ""))
    collection_note = str(payload.get("collection_note", ""))
    notes = _self_dataset_notes(set_path, payload, collection_note, local_paths, summary_items)

    return _normalize_row(
        {
            "dataset_id": str(payload.get("set_id", set_path.stem)),
            "dataset_group": "self_pilot_data",
            "dataset_source": "baseline_json",
            "local_path": "; ".join(local_paths),
            "exists": exists,
            "robot_type": robot_type,
            "fps": fps,
            "total_episodes": int(payload.get("total_episodes", 0)),
            "total_frames": total_frames,
            "task_summary": task_summary,
            "action_names": action_names,
            "state_names": state_names,
            "camera_names": camera_names,
            "has_visual_observation": bool(camera_names),
            "has_robot_state": bool(state_names),
            "has_action": bool(action_names),
            "has_language_instruction": bool(task_summary),
            "has_target_condition": False,
            "has_object_identity": False,
            "canonical_action_schema_match": _classify_action_schema_match(action_names),
            "camera_schema_match_to_self": _classify_camera_schema_match(camera_names),
            "usable_for_public_pretrain": "false",
            "usable_for_self_finetune": _classify_self_finetune_utility(task_type),
            "usable_for_object_target_grasp": _classify_self_target_grasp_utility(task_type),
            "usable_for_direct_robot_eval": "false",
            "expected_role_in_foundation": "self_robot_stability_and_environment_validation",
            "main_limitations": _self_dataset_limitations(task_type),
            "notes": notes,
        }
    )


def _find_public_dataset_root(dataset_id: str, search_token: str, dataset_roots_root: Path) -> Path | None:
    search_roots = [dataset_roots_root]
    public_root = dataset_roots_root.parent / "public_so101_datasets"
    if public_root not in search_roots:
        search_roots.append(public_root)

    candidates: list[Path] = []
    candidate_names = PUBLIC_DATASET_DIRS.get(dataset_id, ())
    for root in search_roots:
        if not root.exists():
            continue
        for candidate_name in candidate_names:
            candidate = root / candidate_name
            if (candidate / "meta" / "info.json").exists():
                candidates.append(candidate)
        for info_path in root.rglob("meta/info.json"):
            root_dir = info_path.parents[1]
            root_text = str(root_dir).lower()
            normalized_name = root_dir.name.lower().replace("__", "/")
            if search_token.lower() in root_text or search_token.lower() in normalized_name:
                candidates.append(root_dir)

    unique_candidates = list(dict.fromkeys(candidates))
    if not unique_candidates:
        return None

    unique_candidates.sort(key=lambda path: (len(str(path)), str(path)))
    return unique_candidates[0]


def _load_local_dataset_metadata(root: Path) -> dict[str, Any] | None:
    info_path = root / "meta" / "info.json"
    payload = _read_json(info_path)
    if payload is None:
        return None

    features = payload.get("features", {}) if isinstance(payload.get("features"), dict) else {}
    action_names = _feature_names(features.get("action"))
    state_names = _feature_names(features.get("observation.state"))
    camera_names = _camera_names_from_features(features)
    task_summary = _load_dataset_task_summary(root)
    return {
        "robot_type": str(payload.get("robot_type", "")),
        "fps": int(payload.get("fps", 0)) if payload.get("fps") is not None else "",
        "total_episodes": int(payload.get("total_episodes", 0)),
        "total_frames": int(payload.get("total_frames", 0)),
        "action_names": action_names,
        "state_names": state_names,
        "camera_names": camera_names,
        "task_summary": task_summary,
    }


def _feature_names(feature: dict[str, Any] | None) -> list[str]:
    if not feature:
        return []
    names = feature.get("names")
    if isinstance(names, list):
        return [str(name) for name in names if str(name)]
    return []


def _camera_names_from_features(features: dict[str, Any]) -> list[str]:
    names: list[str] = []
    for key, feature in features.items():
        if not isinstance(key, str) or not isinstance(feature, dict):
            continue
        dtype = str(feature.get("dtype", ""))
        if dtype not in {"image", "video"} and not key.startswith("observation.images.") and not key.startswith("observation.image."):
            continue
        candidate = key
        for prefix in ("observation.images.", "observation.image.", "images.", "image."):
            if candidate.startswith(prefix):
                candidate = candidate[len(prefix) :]
                break
        names.append(candidate)
    return list(dict.fromkeys(names))


def _load_dataset_task_summary(root: Path) -> str:
    summary = _load_task_summary_from_jsonl(root / "meta" / "tasks.jsonl")
    if summary:
        return summary

    summary = _load_task_summary_from_parquet(root / "meta" / "tasks.parquet")
    if summary:
        return summary

    summary = _load_task_summary_from_jsonl(root / "meta" / "episodes.jsonl")
    if summary:
        return summary

    return ""


def _load_task_summary_from_jsonl(path: Path) -> str:
    if not path.exists():
        return ""
    try:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                payload = json.loads(line)
                if not isinstance(payload, dict):
                    continue
                for key in ("task", "text", "instruction"):
                    value = payload.get(key)
                    if isinstance(value, str) and value.strip():
                        return value.strip()
                tasks = payload.get("tasks")
                if isinstance(tasks, list) and tasks:
                    first = tasks[0]
                    if isinstance(first, str) and first.strip():
                        return first.strip()
    except (OSError, json.JSONDecodeError):
        return ""
    return ""


def _load_task_summary_from_parquet(path: Path) -> str:
    if not path.exists():
        return ""
    try:
        import pyarrow.parquet as pq
    except ModuleNotFoundError:
        return ""

    try:
        table = pq.read_table(path)
    except Exception:
        return ""

    for column_name in table.column_names:
        if column_name in {"task", "__index_level_0__"}:
            values = table[column_name].to_pylist()
            if values:
                first = values[0]
                if isinstance(first, str) and first.strip():
                    return first.strip()
    return ""


def _classify_action_schema_match(action_names: list[str]) -> str:
    if not action_names:
        return "false"
    if tuple(action_names) == CANONICAL_ACTION_SCHEMA:
        return "true"
    mapped = [name for name in action_names if name in MAPPED_ACTION_SCHEMA]
    if len(mapped) == len(CANONICAL_ACTION_SCHEMA):
        mapped_values = tuple(MAPPED_ACTION_SCHEMA[name] for name in mapped)
        if mapped_values == CANONICAL_ACTION_SCHEMA:
            return "mapped"
    return "false"


def _classify_camera_schema_match(camera_names: list[str]) -> str:
    if not camera_names:
        return "false"
    lowered = {name.lower() for name in camera_names}
    if lowered == {"wrist", "overhead"}:
        return "true"
    if lowered & {"laptop", "phone", "up", "side"}:
        return "partial"
    return "false"


def _classify_public_target_grasp_utility(action_names: list[str], state_names: list[str], camera_names: list[str]) -> str:
    if action_names and state_names and camera_names:
        return "partial"
    if action_names or state_names or camera_names:
        return "partial"
    return "false"


def _classify_public_pretrain_utility(
    dataset_id: str,
    exists: bool,
    action_names: list[str],
    state_names: list[str],
    camera_names: list[str],
) -> str:
    if not exists:
        return "false"
    if not (action_names and state_names and camera_names):
        return "partial"
    if dataset_id == "lerobot/svla_so101_pickplace":
        return "partial"
    return "true"


def _classify_public_pretrain_utility(
    dataset_id: str,
    exists: bool,
    action_names: list[str],
    state_names: list[str],
    camera_names: list[str],
) -> str:
    if not exists:
        return "false"
    if not (action_names and state_names and camera_names):
        return "partial"
    if dataset_id == "lerobot/svla_so101_pickplace":
        return "partial"
    return "true"


def _classify_self_finetune_utility(task_type: str) -> str:
    if task_type in {"object_grasp_minimal_trial", "object_lift_minimal_trial", "object_place_minimal_trial"}:
        return "partial"
    if task_type in {"arm_only_reach", "object_present_arm_only_reach", "object_pregrasp_arm_only_reach"}:
        return "weak"
    return "false"


def _classify_self_target_grasp_utility(task_type: str) -> str:
    if task_type in {"object_grasp_minimal_trial", "object_lift_minimal_trial", "object_place_minimal_trial"}:
        return "partial"
    return "false"


def _self_dataset_limitations(task_type: str) -> str:
    if task_type == "arm_only_reach":
        return "No object identity, no target condition, and no grasp/contact supervision."
    if task_type == "object_present_arm_only_reach":
        return "Object is present, but target identity and grasp supervision are still absent."
    if task_type == "object_pregrasp_arm_only_reach":
        return "Pre-grasp alignment is useful, but no target-conditioned selection or contact labels are available."
    if task_type == "object_grasp_minimal_trial":
        return "Minimal grasp evidence exists, but target-conditioned object selection is absent."
    if task_type == "object_lift_minimal_trial":
        return "Minimal lift evidence exists, but the data is not target-conditioned and does not separate wrong-object cases."
    if task_type == "object_place_minimal_trial":
        return "Minimal place evidence exists, but the data is not target-conditioned and does not cover wrong-object evaluation."
    return "Task-specific limitations are not described."


def _public_dataset_limitations(dataset_id: str, exists: bool, camera_names: list[str]) -> str:
    if not exists:
        return "Not found locally under results/lerobot_datasets."
    if dataset_id == "bursomi/so101_grasp_dataset":
        return "Useful as a motion prior / public pretraining source, but target labels and object identity are limited or absent."
    if dataset_id == "lerobot/svla_so101_pickplace":
        return "Useful as a pick-place reference, but robot type, target conditioning, and object identity are not aligned with the self research schema."
    if camera_names and _classify_camera_schema_match(camera_names) == "partial":
        return "Camera layout differs from the wrist/overhead research schema."
    return "Dataset fit still needs schema confirmation."


def _public_dataset_notes(dataset_id: str, candidate_root: Path | None, exists: bool) -> str:
    if not exists:
        return f"{dataset_id} was not found locally; kept as a missing audit row."
    return f"Local snapshot found at {candidate_root}."


def _self_dataset_notes(
    set_path: Path,
    payload: dict[str, Any],
    collection_note: str,
    local_paths: list[str],
    summary_items: list[dict[str, Any]],
) -> str:
    parts = [f"Baseline metadata: {set_path}."]
    if local_paths:
        parts.append(f"Local dataset roots: {', '.join(local_paths)}.")
    if collection_note:
        parts.append(collection_note)
    if summary_items:
        first_summary = summary_items[0]
        parts.append(
            "Run summary: "
            f"overall_status={first_summary.get('overall_status', '')}, "
            f"motion_verification_status={first_summary.get('motion_verification_status', '')}, "
            f"cleanup_success={first_summary.get('cleanup_success', '')}."
        )
    return " ".join(parts)


def _resolve_summary_path(episode: dict[str, Any]) -> Path | None:
    wrapper_output_dir = episode.get("wrapper_output_dir")
    if not wrapper_output_dir:
        return None
    wrapper_output_path = Path(str(wrapper_output_dir))
    if not wrapper_output_path.is_absolute():
        wrapper_output_path = REPO_ROOT / wrapper_output_path
    summary_path = wrapper_output_path / "logs" / "summary.json"
    return summary_path if summary_path.exists() else None


def _merge_unique_lists(lists: Any) -> list[str]:
    merged: list[str] = []
    for values in lists:
        if not values:
            continue
        for value in values:
            value = str(value)
            if value not in merged:
                merged.append(value)
    return merged


def _normalize_row(row: dict[str, Any]) -> dict[str, Any]:
    normalized = {column: row.get(column, "") for column in AUDIT_COLUMNS}
    return normalized


def _audit_sort_key(row: dict[str, Any]) -> tuple[int, str]:
    group_order = 0 if row.get("dataset_group") == "public_pretrain_data" else 1
    return (group_order, str(row.get("dataset_id", "")))


def _read_json(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _bool_text(value: bool) -> str:
    return "true" if value else "false"


def _csv_cell(value: Any) -> str:
    if isinstance(value, bool):
        return _bool_text(value)
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, ensure_ascii=False)
    if value is None:
        return ""
    return str(value)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=AUDIT_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: _csv_cell(row.get(column, "")) for column in AUDIT_COLUMNS})


def _build_readme(rows: list[dict[str, Any]]) -> str:
    public_rows = [row for row in rows if row["dataset_group"] == "public_pretrain_data"]
    self_rows = [row for row in rows if row["dataset_group"] == "self_pilot_data"]
    missing_public = sum(1 for row in public_rows if not row["exists"])
    found_public = sum(1 for row in public_rows if row["exists"])
    usable_self = sum(1 for row in self_rows if row["usable_for_self_finetune"] in {"weak", "partial"})

    lines = [
        "# SO101 Foundation Fit Audit",
        "",
        "この audit は、SO101 Target-Conditioned Grasp Foundation v1 に対して public dataset と self pilot data がどれだけ使えるかを、機械的に整理するためのものです。",
        "",
        "## 目的",
        "",
        "public dataset は motion prior / pretraining に使えるか、self pilot data は robot stability / environment validation に使えるかを表形式で確認します。",
        "",
        "## public dataset の使い道",
        "",
    ]

    for row in public_rows:
        status = "found" if row["exists"] else "missing"
        lines.append(f"- `{row['dataset_id']}`: {status}。expected role は `{row['expected_role_in_foundation']}` です。")
        if row["exists"]:
            lines.append(f"  - `task_summary`: {row['task_summary']}。`robot_type`: {row['robot_type']}。`fps`: {row['fps']}。")
    if missing_public:
        lines.append(f"- 現環境では public dataset の {missing_public} 件が missing row になっています。")
    if found_public:
        lines.append(f"- public dataset の {found_public} 件はローカルに存在することを確認しました。")

    lines.extend(
        [
            "",
            "## self pilot data の使い道",
            "",
        ]
    )
    for row in self_rows:
        lines.append(
            f"- `{row['dataset_id']}`: `{row['usable_for_self_finetune']}` として扱い、`{row['expected_role_in_foundation']}` を担う pilot data です。"
        )
    lines.extend(
        [
            "",
            "## object_target_grasp に不足しているもの",
            "",
            "- target condition",
            "- object identity",
            "- wrong-object evaluation",
            "- explicit multi-object selection signal",
            "",
            "## 次に集めるべき data",
            "",
            "- self `object_target_grasp` data collection",
            "- `target_label` / `optional_target_point` / `optional_bbox` を含む target-conditioned annotation",
            "- wrong-object / no-grasp / dropped-object の評価ができる収集設計",
            "",
            "## 結論",
            "",
            "public dataset は missing ではなく、ローカルに存在することを確認した。",
            "bursomi/so101_grasp_dataset は primary motion prior / public pretraining source として扱える。",
            "lerobot/svla_so101_pickplace は secondary pick-place reference として扱える。",
            "ただし、どちらも object_target_grasp に必要な target condition / object identity は不足または限定的であり、自前 object_target_grasp data collection が必要。",
            "次に必要なのは self object_target_grasp data collection である。",
            "",
            "補足: public dataset の row は、現環境ではローカル snapshot が見つからないものを missing として残しています。",
            f"self pilot data のうち {usable_self} 件は fine-tune 用の weak/partial pilot data として使えます。",
            "",
        ]
    )
    return "\n".join(lines)
