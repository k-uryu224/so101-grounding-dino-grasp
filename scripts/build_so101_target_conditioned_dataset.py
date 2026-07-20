from __future__ import annotations

import argparse
import copy
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from lerobot.research.so101_target_condition import TARGET_NAMES, target_name_to_one_hot

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "so101_lab" / "target_condition"


def build_so101_target_conditioned_dataset(
    *,
    source_dataset_root: str | Path,
    target_dataset_root: str | Path,
    episode_target_map: str | Path,
    target_names_config: str | Path,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> tuple[dict[str, Any], Path, Path]:
    source_dataset_root = Path(source_dataset_root)
    target_dataset_root = Path(target_dataset_root)
    episode_target_map = Path(episode_target_map)
    target_names_config = Path(target_names_config)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    source_info_path = source_dataset_root / "meta" / "info.json"
    source_stats_path = source_dataset_root / "meta" / "stats.json"
    source_readme_path = source_dataset_root / "README.md"
    map_payload = _read_json(episode_target_map)
    target_names_payload = _read_json(target_names_config)
    source_info = _read_json(source_info_path)
    source_stats = _read_json(source_stats_path)

    _validate_episode_target_map(map_payload, source_dataset_root, target_names_payload)

    if target_dataset_root.exists():
        raise FileExistsError(f"target dataset root already exists: {target_dataset_root}")
    shutil.copytree(source_dataset_root, target_dataset_root)

    episode_targets = {int(key): str(value) for key, value in map_payload["episode_targets"].items()}
    target_condition_vectors = {
        name: target_name_to_one_hot(name) for name in _target_names_from_config(target_names_payload)
    }

    parquet_files = sorted((target_dataset_root / "data").glob("**/*.parquet"))
    for parquet_path in parquet_files:
        table = pq.read_table(parquet_path)
        if "episode_index" not in table.schema.names:
            raise ValueError(f"episode_index column missing from {parquet_path}")
        episode_indices = [int(value) for value in table.column("episode_index").to_pylist()]
        target_conditions = []
        for episode_index in episode_indices:
            episode_target = episode_targets.get(episode_index)
            if episode_target is None:
                raise ValueError(f"episode_target map missing episode {episode_index}")
            if episode_target not in target_condition_vectors:
                raise ValueError(f"unknown target label: {episode_target}")
            target_conditions.append(target_condition_vectors[episode_target])
        target_column = pa.array(target_conditions, type=pa.list_(pa.float32()))
        table = table.append_column("observation.target_condition", target_column)
        pq.write_table(table, parquet_path)

    target_feature = {
        "dtype": "float32",
        "shape": [len(_target_names_from_config(target_names_payload))],
        "names": list(_target_names_from_config(target_names_payload)),
    }
    updated_info = copy.deepcopy(source_info)
    updated_info.setdefault("features", {})
    updated_info["features"]["observation.target_condition"] = target_feature
    updated_info["target_condition_dataset"] = True
    updated_info["source_dataset_root"] = str(source_dataset_root)
    updated_info["target_condition_target_names"] = list(_target_names_from_config(target_names_payload))
    (target_dataset_root / "meta" / "info.json").write_text(json.dumps(updated_info, ensure_ascii=False, indent=2), encoding="utf-8")

    updated_stats = copy.deepcopy(source_stats)
    if "observation.state" in source_stats:
        updated_stats["observation.target_condition"] = copy.deepcopy(source_stats["observation.state"])
    else:
        updated_stats["observation.target_condition"] = {}
    (target_dataset_root / "meta" / "stats.json").write_text(json.dumps(updated_stats, ensure_ascii=False, indent=2), encoding="utf-8")

    readme_lines = [
        "# SO101 target-conditioned dataset",
        "",
        "This dataset is a target-conditioned copy of the merged object-target-grasp ACT dataset.",
        "",
        f"- source_dataset_root: `{source_dataset_root}`",
        f"- target_dataset_root: `{target_dataset_root}`",
        f"- target_names_config: `{target_names_config}`",
        f"- episode_target_map: `{episode_target_map}`",
        "",
        "The source dataset remains unchanged.",
        "This copy adds `observation.target_condition` for Phase 11 preparation.",
        "No training run was performed and no hub push was made.",
    ]
    (target_dataset_root / "README.md").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")

    summary = {
        "source_dataset_root": str(source_dataset_root),
        "target_dataset_root": str(target_dataset_root),
        "num_episodes": int(source_info.get("total_episodes", len(episode_targets))),
        "num_frames": int(source_info.get("total_frames", 0)),
        "target_names": list(_target_names_from_config(target_names_payload)),
        "episode_target_counts": dict(sorted(Counter(episode_targets.values()).items())),
        "added_feature": "observation.target_condition",
        "source_dataset_unchanged": True,
        "training_run": False,
        "hub_push": False,
    }

    json_path = output_dir / "target_conditioned_dataset_build_summary.json"
    md_path = output_dir / "target_conditioned_dataset_build_summary.md"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(_build_markdown(summary), encoding="utf-8")
    return summary, json_path, md_path


def run_build_so101_target_conditioned_dataset(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a target-conditioned copy of the SO101 merged dataset.")
    parser.add_argument("--source_dataset_root", required=True, type=Path)
    parser.add_argument("--target_dataset_root", required=True, type=Path)
    parser.add_argument("--episode_target_map", required=True, type=Path)
    parser.add_argument("--target_names_config", required=True, type=Path)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)

    summary, json_path, md_path = build_so101_target_conditioned_dataset(
        source_dataset_root=args.source_dataset_root,
        target_dataset_root=args.target_dataset_root,
        episode_target_map=args.episode_target_map,
        target_names_config=args.target_names_config,
        output_dir=args.output_dir,
    )
    print(json_path)
    print(md_path)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _validate_episode_target_map(
    map_payload: dict[str, Any],
    source_dataset_root: Path,
    target_names_payload: dict[str, Any],
) -> None:
    if str(map_payload.get("dataset_root", "")).strip() != str(source_dataset_root):
        raise ValueError("episode_target_map dataset_root does not match source_dataset_root")
    allowed_target_names = _target_names_from_config(target_names_payload)
    if list(map_payload.get("target_names", [])) != list(allowed_target_names):
        raise ValueError("episode_target_map target_names do not match target_names_config")
    episode_targets = map_payload.get("episode_targets", {})
    if not isinstance(episode_targets, dict) or not episode_targets:
        raise ValueError("episode_target_map episode_targets is empty")
    for key, value in episode_targets.items():
        if str(value) not in allowed_target_names:
            raise ValueError(f"unknown target label in episode_target_map: {value}")
        if not str(key).isdigit():
            raise ValueError(f"episode_target_map episode key is not numeric: {key}")


def _target_names_from_config(target_names_payload: dict[str, Any]) -> list[str]:
    target_names = target_names_payload.get("target_names", [])
    if not isinstance(target_names, list) or not target_names:
        return list(TARGET_NAMES)
    return [str(item) for item in target_names]


def _build_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# SO101 target-conditioned dataset build summary",
        "",
        f"- source_dataset_root: `{summary['source_dataset_root']}`",
        f"- target_dataset_root: `{summary['target_dataset_root']}`",
        f"- num_episodes: `{summary['num_episodes']}`",
        f"- num_frames: `{summary['num_frames']}`",
        f"- target_names: `{summary['target_names']}`",
        f"- episode_target_counts: `{summary['episode_target_counts']}`",
        f"- added_feature: `{summary['added_feature']}`",
        f"- source_dataset_unchanged: `{summary['source_dataset_unchanged']}`",
        f"- training_run: `{summary['training_run']}`",
        f"- hub_push: `{summary['hub_push']}`",
    ]
    return "\n".join(lines) + "\n"


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


if __name__ == "__main__":
    raise SystemExit(run_build_so101_target_conditioned_dataset())
