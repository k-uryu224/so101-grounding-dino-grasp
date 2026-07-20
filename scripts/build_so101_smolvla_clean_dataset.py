from __future__ import annotations

import argparse
import json
import logging
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from lerobot.datasets import LeRobotDataset, delete_episodes, merge_datasets

EXPECTED_TASK = "pick up the sponge block"
EXPECTED_FPS = 10
EXPECTED_EPISODE_LENGTH = 120
EXPECTED_FEATURE_KEYS = [
    "action",
    "episode_index",
    "frame_index",
    "index",
    "observation.images.overhead",
    "observation.images.side",
    "observation.images.wrist",
    "observation.state",
    "task_index",
    "timestamp",
]


@dataclass(frozen=True)
class SourceSpec:
    name: str
    root: Path
    expected_total_episodes: int
    excluded_episode_indices: tuple[int, ...] = ()


DEFAULT_SOURCES = (
    SourceSpec(
        name="v2",
        root=Path("results/lerobot_datasets/so101-sponge-block-smolvla-grasp-v2_20eps"),
        expected_total_episodes=14,
        excluded_episode_indices=(10,),
    ),
    SourceSpec(
        name="v3",
        root=Path("results/lerobot_datasets/so101-sponge-block-smolvla-grasp-v3_extra_7eps"),
        expected_total_episodes=4,
    ),
    SourceSpec(
        name="v4",
        root=Path("results/lerobot_datasets/so101-sponge-block-smolvla-grasp-v4_extra_3eps"),
        expected_total_episodes=3,
    ),
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a clean SO101 SmolVLA sponge-block dataset by excluding failed episodes and merging sources."
    )
    parser.add_argument(
        "--output_root",
        default="results/lerobot_datasets/so101-sponge-block-smolvla-grasp-clean_20eps",
        help="Output dataset root directory.",
    )
    parser.add_argument(
        "--output_repo_id",
        default="k-uryu/so101-sponge-block-smolvla-grasp-clean_20eps",
        help="Output dataset repo id.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete an existing output_root before writing the clean dataset.",
    )
    return parser


def _make_local_dataset(root: Path) -> LeRobotDataset:
    return LeRobotDataset(repo_id=root.name, root=root, download_videos=False)


def _read_data_table(dataset_root: Path) -> pd.DataFrame:
    parquet_paths = sorted((dataset_root / "data").glob("chunk-*/file-*.parquet"))
    if not parquet_paths:
        raise FileNotFoundError(f"No parquet files found under {dataset_root / 'data'}")
    return pd.concat((pd.read_parquet(path) for path in parquet_paths), ignore_index=True)


def _assert_dataset_shape(dataset: LeRobotDataset, *, expected_total_episodes: int, label: str) -> None:
    meta = dataset.meta
    feature_keys = sorted(meta.features.keys())
    if feature_keys != EXPECTED_FEATURE_KEYS:
        raise ValueError(f"{label}: unexpected feature keys {feature_keys}")
    if meta.fps != EXPECTED_FPS:
        raise ValueError(f"{label}: expected fps={EXPECTED_FPS}, got {meta.fps}")
    if meta.total_episodes != expected_total_episodes:
        raise ValueError(
            f"{label}: expected total_episodes={expected_total_episodes}, got {meta.total_episodes}"
        )
    if meta.total_frames != expected_total_episodes * EXPECTED_EPISODE_LENGTH:
        raise ValueError(
            f"{label}: expected total_frames={expected_total_episodes * EXPECTED_EPISODE_LENGTH}, got {meta.total_frames}"
        )
    if meta.tasks is None or list(meta.tasks.index) != [EXPECTED_TASK]:
        raise ValueError(f"{label}: expected single task {EXPECTED_TASK!r}, got {list(meta.tasks.index) if meta.tasks is not None else None}")

    if meta.episodes is None:
        meta.ensure_readable()
    episode_lengths = list(meta.episodes["length"])
    if any(int(length) != EXPECTED_EPISODE_LENGTH for length in episode_lengths):
        raise ValueError(f"{label}: found unexpected episode lengths {episode_lengths}")


def _assert_dataset_indices(dataset: LeRobotDataset, *, expected_total_episodes: int, label: str) -> None:
    df = _read_data_table(dataset.root)
    if len(df) != expected_total_episodes * EXPECTED_EPISODE_LENGTH:
        raise ValueError(f"{label}: expected {expected_total_episodes * EXPECTED_EPISODE_LENGTH} frame rows, got {len(df)}")

    expected_episode_indices = list(range(expected_total_episodes))
    actual_episode_indices = sorted(int(value) for value in df["episode_index"].unique())
    if actual_episode_indices != expected_episode_indices:
        raise ValueError(f"{label}: expected episode_index {expected_episode_indices}, got {actual_episode_indices}")

    expected_global_indices = list(range(len(df)))
    actual_global_indices = df["index"].tolist()
    if actual_global_indices != expected_global_indices:
        raise ValueError(f"{label}: global index is not contiguous from 0 to {len(df) - 1}")

    for episode_index, episode_df in df.groupby("episode_index", sort=True):
        episode_df = episode_df.sort_values("frame_index")
        frame_indices = episode_df["frame_index"].tolist()
        if frame_indices != list(range(EXPECTED_EPISODE_LENGTH)):
            raise ValueError(
                f"{label}: episode_index={episode_index} has unexpected frame_index range "
                f"{frame_indices[:3]}...{frame_indices[-3:]}"
            )
        task_indices = sorted(set(int(value) for value in episode_df["task_index"].tolist()))
        if task_indices != [0]:
            raise ValueError(f"{label}: expected task_index [0] in every frame, got {task_indices}")

    for video_key in ("observation.images.wrist", "observation.images.side", "observation.images.overhead"):
        for episode_index in expected_episode_indices:
            video_path = dataset.root / dataset.meta.get_video_file_path(episode_index, video_key)
            if not video_path.exists():
                raise FileNotFoundError(f"{label}: missing video for {video_key} episode_index={episode_index}: {video_path}")


def _summarize_dataset(dataset: LeRobotDataset, label: str) -> dict[str, Any]:
    feature_keys = sorted(dataset.meta.features.keys())
    summary = {
        "label": label,
        "root": str(dataset.root),
        "repo_id": dataset.repo_id,
        "total_episodes": dataset.meta.total_episodes,
        "total_frames": dataset.meta.total_frames,
        "fps": dataset.meta.fps,
        "features": feature_keys,
        "tasks": list(dataset.meta.tasks.index) if dataset.meta.tasks is not None else [],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args(argv)

    output_root = Path(args.output_root)
    if output_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"{output_root} already exists. Pass --overwrite to replace it.")
        shutil.rmtree(output_root)

    source_datasets: dict[str, LeRobotDataset] = {}
    for spec in DEFAULT_SOURCES:
        dataset = _make_local_dataset(spec.root)
        _assert_dataset_shape(dataset, expected_total_episodes=spec.expected_total_episodes, label=spec.name)
        source_datasets[spec.name] = dataset
        _summarize_dataset(dataset, spec.name)

    with tempfile.TemporaryDirectory(prefix="so101_smolvla_clean_merge_") as tmpdir:
        cleaned_v2_root = Path(tmpdir) / "v2_clean"
        cleaned_v2 = delete_episodes(
            source_datasets["v2"],
            episode_indices=list(DEFAULT_SOURCES[0].excluded_episode_indices),
            output_dir=cleaned_v2_root,
            repo_id="so101-sponge-block-smolvla-grasp-v2_clean_tmp",
        )
        _assert_dataset_shape(cleaned_v2, expected_total_episodes=13, label="v2_clean_tmp")

        merged = merge_datasets(
            [cleaned_v2, source_datasets["v3"], source_datasets["v4"]],
            output_repo_id=args.output_repo_id,
            output_dir=output_root,
        )

    _assert_dataset_shape(merged, expected_total_episodes=20, label="clean_output")
    _assert_dataset_indices(merged, expected_total_episodes=20, label="clean_output")
    output_summary = _summarize_dataset(merged, "clean_output")

    print("Final clean dataset checks:")
    print(f"  total_episodes: {output_summary['total_episodes']}")
    print(f"  total_frames: {output_summary['total_frames']}")
    print(f"  fps: {output_summary['fps']}")
    print("  features:")
    for feature_name in output_summary["features"]:
        print(f"    - {feature_name}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
