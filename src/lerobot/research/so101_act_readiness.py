from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BASELINE_DIR = REPO_ROOT / "configs" / "so101_lab" / "baselines"
DEFAULT_RESULTS_ROOT = REPO_ROOT / "results" / "so101_lab"
DEFAULT_PUBLIC_DATASET_ROOT = REPO_ROOT / "results" / "public_so101_datasets"
DEFAULT_SELF_DATASET_ROOT = REPO_ROOT / "results" / "lerobot_datasets"
DEFAULT_OUTPUT_DIR = DEFAULT_RESULTS_ROOT / "act_readiness_audit"

CANONICAL_ACTION_SCHEMA = (
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
)
CANONICAL_STATE_SCHEMA = CANONICAL_ACTION_SCHEMA
SELF_CAMERA_SCHEMA = ("wrist", "overhead")

PUBLIC_DATASETS = (
    {
        "dataset_id": "bursomi/so101_grasp_dataset",
        "expected_training_role": "public_motion_prior_pretrain",
        "local_dir_names": ("bursomi__so101_grasp_dataset", "bursomi/so101_grasp_dataset", "so101_grasp_dataset"),
        "recommended_use_for_act": "ACT pretraining for generic grasp/pick-place motion prior",
    },
    {
        "dataset_id": "lerobot/svla_so101_pickplace",
        "expected_training_role": "secondary_pickplace_pretrain_reference",
        "local_dir_names": ("lerobot__svla_so101_pickplace", "lerobot/svla_so101_pickplace", "svla_so101_pickplace"),
        "recommended_use_for_act": "secondary ACT pretraining/reference only",
    },
)

SELF_PILOT_SET_IDS = (
    "simple_arm_only_reach_set_v1",
    "object_present_arm_only_reach_set_v1",
    "object_pregrasp_arm_only_reach_set_v1",
    "object_grasp_minimal_trial_set_v1",
    "object_lift_minimal_trial_set_v1",
    "object_place_minimal_trial_set_v1",
)

PLANNED_DATASETS = (
    {
        "dataset_id": "object_target_grasp_v1",
        "expected_training_role": "main_self_finetune_and_eval_data",
        "recommended_use_for_act": "main ACT finetune and real-robot evaluation dataset",
    },
)

AUDIT_COLUMNS = (
    "dataset_id",
    "dataset_group",
    "exists",
    "expected_training_role",
    "robot_type",
    "fps",
    "action_schema",
    "state_schema",
    "camera_schema",
    "task_instruction_schema",
    "target_condition_schema",
    "canonical_action_schema_match",
    "canonical_state_schema_match",
    "camera_schema_ready",
    "instruction_condition_ready",
    "target_condition_ready",
    "quality_filter_ready",
    "train_val_split_ready",
    "can_train_act_directly",
    "requires_action_mapping",
    "requires_camera_mapping",
    "requires_task_instruction_mapping",
    "requires_target_condition_collection",
    "requires_quality_filter",
    "recommended_preprocessing_steps",
    "recommended_use_for_act",
    "main_blockers",
    "notes",
)


def generate_so101_act_readiness_audit(
    *,
    baseline_dir: str | Path = DEFAULT_BASELINE_DIR,
    results_root: str | Path = DEFAULT_RESULTS_ROOT,
    public_dataset_root: str | Path = DEFAULT_PUBLIC_DATASET_ROOT,
    self_dataset_root: str | Path = DEFAULT_SELF_DATASET_ROOT,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> tuple[list[dict[str, Any]], Path, Path, Path]:
    baseline_dir = Path(baseline_dir)
    results_root = Path(results_root)
    public_dataset_root = Path(public_dataset_root)
    self_dataset_root = Path(self_dataset_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for spec in PUBLIC_DATASETS:
        rows.append(_build_public_row(spec, public_dataset_root))
    for set_id in SELF_PILOT_SET_IDS:
        rows.append(_build_self_pilot_row(set_id, baseline_dir, self_dataset_root))
    for spec in PLANNED_DATASETS:
        rows.append(_build_planned_row(spec))

    rows.sort(key=_sort_key)

    csv_path = output_dir / "so101_act_readiness_audit.csv"
    json_path = output_dir / "so101_act_readiness_audit.json"
    readme_path = output_dir / "README.md"

    _write_csv(csv_path, rows)
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    readme_path.write_text(_build_readme(rows), encoding="utf-8")
    return rows, csv_path, json_path, readme_path


def run_audit_so101_act_readiness(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit ACT baseline training readiness for SO101 datasets.")
    parser.add_argument("--baseline-dir", type=Path, default=DEFAULT_BASELINE_DIR)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--public-dataset-root", type=Path, default=DEFAULT_PUBLIC_DATASET_ROOT)
    parser.add_argument("--self-dataset-root", type=Path, default=DEFAULT_SELF_DATASET_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)

    _, csv_path, json_path, readme_path = generate_so101_act_readiness_audit(
        baseline_dir=args.baseline_dir,
        results_root=args.results_root,
        public_dataset_root=args.public_dataset_root,
        self_dataset_root=args.self_dataset_root,
        output_dir=args.output_dir,
    )
    print(csv_path)
    print(json_path)
    print(readme_path)
    return 0


def _build_public_row(spec: dict[str, Any], public_dataset_root: Path) -> dict[str, Any]:
    local_path = _find_public_dataset_root(spec["dataset_id"], spec["local_dir_names"], public_dataset_root)
    metadata = _load_dataset_metadata(local_path) if local_path else None
    task_instruction = _load_task_instruction(local_path) if local_path else ""
    action_schema = metadata["action_schema"] if metadata else []
    state_schema = metadata["state_schema"] if metadata else []
    camera_schema = metadata["camera_schema"] if metadata else []
    robot_type = metadata["robot_type"] if metadata else ""
    fps = metadata["fps"] if metadata else ""
    total_episodes = metadata["total_episodes"] if metadata else 0
    total_frames = metadata["total_frames"] if metadata else 0

    action_match = _classify_action_schema_match(action_schema)
    state_match = _classify_state_schema_match(state_schema)
    camera_ready = _classify_public_camera_ready(camera_schema)
    instruction_ready = "true" if task_instruction else "false"
    quality_ready = "partial" if metadata else "false"
    split_ready = "partial" if metadata and total_episodes else "false"
    target_ready = "false"

    requires_action_mapping = action_match == "mapped"
    requires_camera_mapping = camera_ready == "partial"
    requires_task_instruction_mapping = bool(task_instruction)
    requires_target_condition_collection = True
    requires_quality_filter = quality_ready != "true"

    return _normalize_row(
        {
            "dataset_id": spec["dataset_id"],
            "dataset_group": "public_dataset",
            "exists": metadata is not None,
            "expected_training_role": spec["expected_training_role"],
            "robot_type": robot_type,
            "fps": fps,
            "action_schema": action_schema,
            "state_schema": state_schema,
            "camera_schema": camera_schema,
            "task_instruction_schema": task_instruction,
            "target_condition_schema": "absent",
            "canonical_action_schema_match": action_match,
            "canonical_state_schema_match": state_match,
            "camera_schema_ready": camera_ready,
            "instruction_condition_ready": instruction_ready,
            "target_condition_ready": target_ready,
            "quality_filter_ready": quality_ready,
            "train_val_split_ready": split_ready,
            "can_train_act_directly": "partial" if metadata else "false",
            "requires_action_mapping": requires_action_mapping,
            "requires_camera_mapping": requires_camera_mapping,
            "requires_task_instruction_mapping": requires_task_instruction_mapping,
            "requires_target_condition_collection": requires_target_condition_collection,
            "requires_quality_filter": requires_quality_filter,
            "recommended_preprocessing_steps": _public_preprocessing_steps(spec["dataset_id"], requires_action_mapping, requires_camera_mapping),
            "recommended_use_for_act": spec["recommended_use_for_act"],
            "main_blockers": _public_main_blockers(spec["dataset_id"], metadata is not None, robot_type, action_match, camera_ready),
            "notes": _public_notes(spec["dataset_id"], local_path, total_episodes, total_frames, task_instruction),
        }
    )


def _build_self_pilot_row(set_id: str, baseline_dir: Path, self_dataset_root: Path) -> dict[str, Any]:
    payload = _read_json(baseline_dir / f"{set_id}.json")
    episodes = [episode for episode in (payload or {}).get("episodes", []) if isinstance(episode, dict)]
    local_paths = [Path(str(episode.get("dataset_root", ""))) for episode in episodes if episode.get("dataset_root")]
    local_paths = [path for path in local_paths if path.exists()]
    metadata_items = [meta for meta in (_load_dataset_metadata(path) for path in local_paths) if meta is not None]
    first_metadata = metadata_items[0] if metadata_items else None

    task_instruction = str((payload or {}).get("task_instruction", ""))
    action_schema = first_metadata["action_schema"] if first_metadata else []
    state_schema = first_metadata["state_schema"] if first_metadata else []
    camera_schema = first_metadata["camera_schema"] if first_metadata else []
    robot_type = first_metadata["robot_type"] if first_metadata else ""
    fps = first_metadata["fps"] if first_metadata else ""
    total_episodes = int((payload or {}).get("total_episodes", 0))
    total_frames = sum(int(meta["total_frames"]) for meta in metadata_items)
    task_family = str((payload or {}).get("task_type", ""))

    action_match = _classify_action_schema_match(action_schema)
    state_match = _classify_state_schema_match(state_schema)
    camera_ready = "false" if not camera_schema else _classify_public_camera_ready(camera_schema)
    instruction_ready = "true" if task_instruction else "false"
    target_ready = "false"
    quality_ready = "true" if payload else "false"
    split_ready = "partial" if total_episodes else "false"

    if task_family in {"object_grasp_minimal_trial", "object_lift_minimal_trial", "object_place_minimal_trial"}:
        can_train = "partial"
    elif task_family in {"arm_only_reach", "object_present_arm_only_reach", "object_pregrasp_arm_only_reach"}:
        can_train = "weak"
    else:
        can_train = "false"

    return _normalize_row(
        {
            "dataset_id": set_id,
            "dataset_group": "self_pilot_data",
            "exists": payload is not None and bool(metadata_items),
            "expected_training_role": "local_robot_validation",
            "robot_type": robot_type,
            "fps": fps,
            "action_schema": action_schema,
            "state_schema": state_schema,
            "camera_schema": camera_schema,
            "task_instruction_schema": task_instruction,
            "target_condition_schema": "absent",
            "canonical_action_schema_match": action_match,
            "canonical_state_schema_match": state_match,
            "camera_schema_ready": camera_ready,
            "instruction_condition_ready": instruction_ready,
            "target_condition_ready": target_ready,
            "quality_filter_ready": quality_ready,
            "train_val_split_ready": split_ready,
            "can_train_act_directly": can_train,
            "requires_action_mapping": False,
            "requires_camera_mapping": False,
            "requires_task_instruction_mapping": bool(task_instruction),
            "requires_target_condition_collection": True,
            "requires_quality_filter": True,
            "recommended_preprocessing_steps": _self_preprocessing_steps(task_family),
            "recommended_use_for_act": "debugging, validation, warm-start only",
            "main_blockers": _self_main_blockers(task_family, camera_schema),
            "notes": _self_notes(set_id, payload, local_paths, total_episodes, total_frames),
        }
    )


def _build_planned_row(spec: dict[str, Any]) -> dict[str, Any]:
    return _normalize_row(
        {
            "dataset_id": spec["dataset_id"],
            "dataset_group": "planned_future_dataset",
            "exists": False,
            "expected_training_role": spec["expected_training_role"],
            "robot_type": "",
            "fps": "",
            "action_schema": list(CANONICAL_ACTION_SCHEMA),
            "state_schema": list(CANONICAL_STATE_SCHEMA),
            "camera_schema": list(SELF_CAMERA_SCHEMA),
            "task_instruction_schema": "planned target-conditioned instruction",
            "target_condition_schema": "planned: target_label / optional_target_point / optional_bbox",
            "canonical_action_schema_match": "planned",
            "canonical_state_schema_match": "planned",
            "camera_schema_ready": "planned",
            "instruction_condition_ready": "planned",
            "target_condition_ready": "planned",
            "quality_filter_ready": "planned",
            "train_val_split_ready": "planned",
            "can_train_act_directly": "planned",
            "requires_action_mapping": False,
            "requires_camera_mapping": False,
            "requires_task_instruction_mapping": False,
            "requires_target_condition_collection": True,
            "requires_quality_filter": True,
            "recommended_preprocessing_steps": [
                "collect target_condition labels",
                "record wrist/overhead camera observations",
                "define train/val split",
                "apply ACT preprocessing",
            ],
            "recommended_use_for_act": spec["recommended_use_for_act"],
            "main_blockers": "Dataset not yet collected; target-conditioned data and real-robot episodes are still missing.",
            "notes": "Planned future dataset row for the main ACT finetune and real-robot evaluation dataset.",
        }
    )


def _find_public_dataset_root(dataset_id: str, local_dir_names: tuple[str, ...], public_dataset_root: Path) -> Path | None:
    search_roots = [public_dataset_root]
    fallback_root = public_dataset_root.parent / "lerobot_datasets"
    if fallback_root not in search_roots:
        search_roots.append(fallback_root)

    candidates: list[Path] = []
    for root in search_roots:
        if not root.exists():
            continue
        owner, repo = dataset_id.split("/", 1)
        explicit_candidates = (
            root / f"{owner}__{repo}",
            root / owner / repo,
            root / repo,
        )
        for candidate in explicit_candidates:
            if (candidate / "meta" / "info.json").exists():
                candidates.append(candidate)
        for candidate_name in local_dir_names:
            candidate = root / candidate_name
            if (candidate / "meta" / "info.json").exists():
                candidates.append(candidate)
        for info_path in root.rglob("meta/info.json"):
            root_dir = info_path.parents[1]
            root_name = root_dir.name.lower()
            if owner in root_name or repo in root_name:
                candidates.append(root_dir)

    unique_candidates = list(dict.fromkeys(candidates))
    if not unique_candidates:
        return None
    unique_candidates.sort(key=lambda path: (len(str(path)), str(path)))
    return unique_candidates[0]


def _load_dataset_metadata(root: Path) -> dict[str, Any] | None:
    info_path = root / "meta" / "info.json"
    payload = _read_json(info_path)
    if payload is None:
        return None

    features = payload.get("features", {}) if isinstance(payload.get("features"), dict) else {}
    action_schema = _feature_names(features.get("action"))
    state_schema = _feature_names(features.get("observation.state"))
    camera_schema = _camera_names_from_features(features)
    return {
        "robot_type": str(payload.get("robot_type", "")),
        "fps": int(payload.get("fps", 0)) if payload.get("fps") is not None else "",
        "total_episodes": int(payload.get("total_episodes", 0)),
        "total_frames": int(payload.get("total_frames", 0)),
        "action_schema": action_schema,
        "state_schema": state_schema,
        "camera_schema": camera_schema,
    }


def _load_task_instruction(root: Path) -> str:
    summary = _load_task_instruction_from_jsonl(root / "meta" / "tasks.jsonl")
    if summary:
        return summary

    summary = _load_task_instruction_from_parquet(root / "meta" / "tasks.parquet")
    if summary:
        return summary

    summary = _load_task_instruction_from_jsonl(root / "meta" / "episodes.jsonl")
    if summary:
        return summary

    return ""


def _load_task_instruction_from_jsonl(path: Path) -> str:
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


def _load_task_instruction_from_parquet(path: Path) -> str:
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
        if not isinstance(feature, dict):
            continue
        dtype = str(feature.get("dtype", ""))
        if dtype not in {"image", "video"} and not key.startswith("observation.images.") and not key.startswith("observation.image."):
            continue
        camera_name = key
        for prefix in ("observation.images.", "observation.image.", "images.", "image."):
            if camera_name.startswith(prefix):
                camera_name = camera_name[len(prefix) :]
                break
        names.append(camera_name)
    return list(dict.fromkeys(names))


def _classify_action_schema_match(action_schema: list[str]) -> str:
    if not action_schema:
        return "false"
    if tuple(action_schema) == CANONICAL_ACTION_SCHEMA:
        return "true"
    mapped = [name for name in action_schema if name in {
        "main_shoulder_pan",
        "main_shoulder_lift",
        "main_elbow_flex",
        "main_wrist_flex",
        "main_wrist_roll",
        "main_gripper",
    }]
    if len(mapped) == len(CANONICAL_ACTION_SCHEMA):
        return "mapped"
    return "false"


def _classify_state_schema_match(state_schema: list[str]) -> str:
    if not state_schema:
        return "false"
    if tuple(state_schema) == CANONICAL_STATE_SCHEMA:
        return "true"
    mapped = [name for name in state_schema if name in {
        "main_shoulder_pan",
        "main_shoulder_lift",
        "main_elbow_flex",
        "main_wrist_flex",
        "main_wrist_roll",
        "main_gripper",
    }]
    if len(mapped) == len(CANONICAL_STATE_SCHEMA):
        return "mapped"
    return "false"


def _classify_public_camera_ready(camera_schema: list[str]) -> str:
    if not camera_schema:
        return "false"
    lowered = {name.lower() for name in camera_schema}
    if lowered == set(SELF_CAMERA_SCHEMA):
        return "true"
    return "partial"


def _public_preprocessing_steps(dataset_id: str, requires_action_mapping: bool, requires_camera_mapping: bool) -> list[str]:
    steps = [
        "normalize task_instruction into the ACT training manifest",
        "apply quality filter before train/val split",
        "create or verify train/val split",
    ]
    if requires_action_mapping:
        steps.insert(0, "map public action names to the canonical .pos schema")
    if requires_camera_mapping:
        steps.insert(1, "map public camera names to the self wrist/overhead schema")
    if dataset_id == "lerobot/svla_so101_pickplace":
        steps.append("treat as secondary reference only because robot_type differs from the self SO101 datasets")
    return steps


def _self_preprocessing_steps(task_family: str) -> list[str]:
    steps = [
        "keep canonical SO101 action/state names",
        "apply the quality table / accepted-baseline filter",
        "create train/val split from local pilot episodes",
    ]
    if task_family in {"arm_only_reach", "object_present_arm_only_reach", "object_pregrasp_arm_only_reach"}:
        steps.insert(0, "use as debugging, validation, and warm-start data only")
    else:
        steps.insert(0, "use as partial ACT training data and validation support")
    return steps


def _public_main_blockers(dataset_id: str, exists: bool, robot_type: str, action_match: str, camera_ready: str) -> str:
    if not exists:
        return "Public dataset metadata not found locally."
    blockers = []
    if action_match != "true":
        blockers.append("action schema mapping is needed")
    if camera_ready != "true":
        blockers.append("camera schema mapping is needed")
    blockers.append("target condition and object identity are not available")
    if dataset_id == "lerobot/svla_so101_pickplace" and robot_type == "so100_follower":
        blockers.append("robot_type differs from the self SO101 rollout target")
    return "; ".join(blockers)


def _self_main_blockers(task_family: str, camera_schema: list[str]) -> str:
    blockers = ["target condition is absent"]
    if not camera_schema:
        blockers.append("current local pilot data does not provide camera features")
    if task_family in {"arm_only_reach", "object_present_arm_only_reach", "object_pregrasp_arm_only_reach"}:
        blockers.append("not enough for main object_target_grasp finetuning")
    else:
        blockers.append("not yet sufficient for main object_target_grasp finetuning")
    return "; ".join(blockers)


def _public_notes(dataset_id: str, local_path: Path | None, total_episodes: int, total_frames: int, task_instruction: str) -> str:
    parts = [f"Local path: {local_path}." if local_path else f"{dataset_id} missing locally."]
    if task_instruction:
        parts.append(f"task_instruction: {task_instruction}.")
    parts.append(f"episodes={total_episodes}, frames={total_frames}.")
    return " ".join(parts)


def _self_notes(set_id: str, payload: dict[str, Any] | None, local_paths: list[Path], total_episodes: int, total_frames: int) -> str:
    parts = [f"Set metadata: configs/so101_lab/baselines/{set_id}.json."]
    if local_paths:
        parts.append("Local dataset roots: " + ", ".join(str(path) for path in local_paths) + ".")
    if payload and payload.get("collection_note"):
        parts.append(str(payload["collection_note"]))
    parts.append(f"episodes={total_episodes}, frames={total_frames}.")
    return " ".join(parts)


def _sort_key(row: dict[str, Any]) -> tuple[int, str]:
    group_order = 0 if row["dataset_group"] == "public_dataset" else 1 if row["dataset_group"] == "self_pilot_data" else 2
    return (group_order, str(row["dataset_id"]))


def _read_json(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _normalize_row(row: dict[str, Any]) -> dict[str, Any]:
    return {column: row.get(column, "") for column in AUDIT_COLUMNS}


def _csv_cell(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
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
    public_rows = [row for row in rows if row["dataset_group"] == "public_dataset"]
    self_rows = [row for row in rows if row["dataset_group"] == "self_pilot_data"]
    planned_rows = [row for row in rows if row["dataset_group"] == "planned_future_dataset"]

    lines = [
        "# SO101 ACT Readiness Audit",
        "",
        "この audit は、SO101 Target-Conditioned Grasp Foundation v1 に対して、どの dataset を ACT baseline training にそのまま入れられるか、どの前処理が必要かを整理するためのものです。",
        "",
        "## ACT baseline の意味",
        "",
        "ここでいう ACT baseline は、canonical な SO101 action/state schema と camera schema をそろえたうえで、instruction と target 条件を学習へ渡す最初の基準モデルです。",
        "",
        "## public dataset の扱い",
        "",
    ]

    for row in public_rows:
        lines.append(
            f"- `{row['dataset_id']}`: `{row['expected_training_role']}`。`can_train_act_directly={row['can_train_act_directly']}`、`requires_action_mapping={row['requires_action_mapping']}`、`requires_camera_mapping={row['requires_camera_mapping']}` です。"
        )

    lines.extend(
        [
            "",
            "public dataset は ACT pretraining には有用ですが、target-conditioned grasp には target condition と object identity が足りません。",
            "",
            "## self pilot data の扱い",
            "",
        ]
    )
    for row in self_rows:
        lines.append(
            f"- `{row['dataset_id']}`: `{row['can_train_act_directly']}`。`expected_training_role={row['expected_training_role']}` です。"
        )

    lines.extend(
        [
            "",
            "self pilot data は実機基盤確認には有用ですが、本命 training data ではありません。",
            "object_target_grasp_v1 data collection が main self finetune / eval data になります。",
            "",
            "## object_target_grasp_v1 planned row",
            "",
        ]
    )
    for row in planned_rows:
        lines.append(
            f"- `{row['dataset_id']}`: planned row として登録し、`{row['recommended_use_for_act']}` を目標にします。"
        )

    lines.extend(
        [
            "",
            "## ACT に入れる前の前処理",
            "",
            "- action name mapping",
            "- camera name mapping",
            "- task instruction mapping",
            "- quality filter",
            "- train/val split",
            "",
            "## 結論",
            "",
            "public dataset は ACT pretraining に使えるが、target-conditioned grasp には target condition が不足している。",
            "self pilot data は debugging / validation / warm-start には有用だが、main ACT finetune データではない。",
            "本命は `object_target_grasp_v1` の self data collection である。",
        ]
    )
    return "\n".join(lines)
