from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from lerobot.research.so101_target_condition import TARGET_NAMES

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE_PATH = REPO_ROOT / "configs" / "so101_lab" / "baselines" / "object_target_grasp_v1_10demo_set.json"
DEFAULT_MANIFEST_PATH = REPO_ROOT / "configs" / "so101_lab" / "training_manifests" / "object_target_grasp_v1_10demo_manifest.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "so101_lab" / "target_condition"


def inspect_so101_dataset_episode_targets(
    *,
    dataset_root: str | Path,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    baseline_path: str | Path = DEFAULT_BASELINE_PATH,
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
) -> tuple[dict[str, Any], Path, Path]:
    dataset_root = Path(dataset_root)
    output_dir = Path(output_dir)
    baseline_path = Path(baseline_path)
    manifest_path = Path(manifest_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    info_path = dataset_root / "meta" / "info.json"
    tasks_path = dataset_root / "meta" / "tasks.parquet"
    info_payload = _read_json(info_path)
    baseline_payload = _read_json(baseline_path)
    manifest_payload = _read_json(manifest_path)

    tasks_table = pq.read_table(tasks_path)
    task_rows = tasks_table.to_pydict()
    task_indices = [int(value) for value in task_rows.get("task_index", [])]
    task_texts = [str(value) for value in task_rows.get("task", [])]
    task_by_index = {index: task for index, task in zip(task_indices, task_texts)}

    episode_counts = _count_episode_frames(dataset_root)
    baseline_episodes = [
        episode
        for episode in baseline_payload.get("episodes", [])
        if isinstance(episode, dict) and str(episode.get("dataset_root", "")) == str(dataset_root)
    ]
    baseline_by_episode = {int(episode.get("episode", -1)): episode for episode in baseline_episodes if str(episode.get("episode", "")).isdigit() or isinstance(episode.get("episode"), int)}

    rows: list[dict[str, Any]] = []
    candidate_targets: list[str] = []
    needs_manual_label_count = 0
    for episode_id in sorted(episode_counts):
        task_text = task_by_index.get(episode_id, "")
        baseline_episode = baseline_by_episode.get(episode_id, {})
        candidate_target = str(baseline_episode.get("target_label", "")).strip()
        candidate_source = "baseline_metadata" if candidate_target else "task_text"
        if not candidate_target:
            candidate_target = _infer_target_from_task(task_text)
        needs_manual_label = candidate_target not in TARGET_NAMES
        if needs_manual_label:
            needs_manual_label_count += 1
        if candidate_target:
            candidate_targets.append(candidate_target)
        rows.append(
            {
                "episode_id": episode_id,
                "frame_count": episode_counts.get(episode_id, 0),
                "task_index": episode_id,
                "task_text": task_text,
                "candidate_target": candidate_target,
                "candidate_target_source": candidate_source,
                "candidate_confidence": 1.0 if candidate_source == "baseline_metadata" and candidate_target else 0.65 if candidate_target else 0.0,
                "needs_manual_label": needs_manual_label,
                "note": _build_note(task_text, candidate_target, candidate_source),
            }
        )

    available_metadata_keys = sorted(set(info_payload.keys()) | {"task_index", "task"} | set(tasks_table.schema.names))
    summary = {
        "dataset_root": str(dataset_root),
        "baseline_path": str(baseline_path),
        "manifest_path": str(manifest_path),
        "num_episodes": int(info_payload.get("total_episodes", len(episode_counts))),
        "episode_ids": sorted(episode_counts),
        "frame_counts": {str(episode_id): int(count) for episode_id, count in sorted(episode_counts.items())},
        "available_metadata_keys": available_metadata_keys,
        "task_fields": list(tasks_table.schema.names),
        "candidate_target_counts": dict(sorted(Counter(candidate_targets).items())),
        "needs_manual_label_count": needs_manual_label_count,
        "all_labels_resolved": needs_manual_label_count == 0,
        "target_names": list(TARGET_NAMES),
    }

    json_path = output_dir / "episode_target_inspection.json"
    md_path = output_dir / "episode_target_inspection.md"
    json_path.write_text(
        json.dumps(
            {
                "summary": summary,
                "rows": rows,
                "source_info": {
                    "codebase_version": info_payload.get("codebase_version", ""),
                    "fps": info_payload.get("fps", 0),
                    "robot_type": info_payload.get("robot_type", ""),
                },
                "baseline_metadata": manifest_payload.get("public_pretraining_sources", []),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    md_path.write_text(_build_markdown(summary, rows), encoding="utf-8")
    return summary, json_path, md_path


def run_inspect_so101_dataset_episode_targets(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect SO101 dataset episodes for target labels.")
    parser.add_argument("--dataset_root", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--baseline_path", type=Path, default=DEFAULT_BASELINE_PATH)
    parser.add_argument("--manifest_path", type=Path, default=DEFAULT_MANIFEST_PATH)
    args = parser.parse_args(argv)

    summary, json_path, md_path = inspect_so101_dataset_episode_targets(
        dataset_root=args.dataset_root,
        output_dir=args.output_dir,
        baseline_path=args.baseline_path,
        manifest_path=args.manifest_path,
    )
    print(json_path)
    print(md_path)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _count_episode_frames(dataset_root: Path) -> dict[int, int]:
    counts: Counter[int] = Counter()
    for parquet_path in sorted((dataset_root / "data").glob("**/*.parquet")):
        table = pq.read_table(parquet_path, columns=["episode_index"])
        for value in table.column("episode_index").to_pylist():
            counts[int(value)] += 1
    return dict(sorted(counts.items()))


def _infer_target_from_task(task_text: str) -> str:
    lowered = task_text.lower()
    if "pen" in lowered:
        return "pen"
    if "white box" in lowered or "white_box" in lowered or "eraser" in lowered:
        return "white_box"
    return ""


def _build_note(task_text: str, candidate_target: str, candidate_source: str) -> str:
    if not candidate_target:
        return "manual label required"
    if candidate_source == "baseline_metadata":
        return f"baseline metadata indicates {candidate_target}"
    return f"inferred from task text: {task_text}"


def _build_markdown(summary: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    lines = [
        "# SO101 dataset episode target inspection",
        "",
        f"- dataset_root: `{summary['dataset_root']}`",
        f"- num_episodes: `{summary['num_episodes']}`",
        f"- all_labels_resolved: `{summary['all_labels_resolved']}`",
        f"- needs_manual_label_count: `{summary['needs_manual_label_count']}`",
        "",
        "| episode_id | frame_count | task_text | candidate_target | needs_manual_label |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['episode_id']} | {row['frame_count']} | {row['task_text']} | {row['candidate_target']} | {row['needs_manual_label']} |"
        )
    lines.append("")
    return "\n".join(lines)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


if __name__ == "__main__":
    raise SystemExit(run_inspect_so101_dataset_episode_targets())
