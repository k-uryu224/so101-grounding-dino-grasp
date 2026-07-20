from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

from lerobot.datasets import LeRobotDataset
from lerobot.utils.io_utils import load_json, write_json

EXPECTED_TASK = "pick up the sponge block"
EXPECTED_TOTAL_EPISODES = 20
EXPECTED_FRAMES_PER_EPISODE = 120
EXPECTED_TOTAL_FRAMES = EXPECTED_TOTAL_EPISODES * EXPECTED_FRAMES_PER_EPISODE
EXPECTED_FPS = 10

CAMERA_KEY_MAP = {
    "observation.images.overhead": "observation.images.camera1",
    "observation.images.side": "observation.images.camera2",
    "observation.images.wrist": "observation.images.camera3",
}

EXPECTED_OUTPUT_FEATURE_KEYS = [
    "action",
    "episode_index",
    "frame_index",
    "index",
    "observation.images.camera1",
    "observation.images.camera2",
    "observation.images.camera3",
    "observation.state",
    "task_index",
    "timestamp",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert SO101 clean dataset camera keys to SmolVLA camera1/camera2/camera3 keys."
    )
    parser.add_argument(
        "--input_root",
        default="results/lerobot_datasets/so101-sponge-block-smolvla-grasp-clean_20eps",
        help="Input clean dataset root directory.",
    )
    parser.add_argument(
        "--output_root",
        default="results/lerobot_datasets/so101-sponge-block-smolvla-grasp-smolvla_20eps",
        help="Output dataset root directory.",
    )
    parser.add_argument(
        "--output_repo_id",
        default="k-uryu/so101-sponge-block-smolvla-grasp-smolvla_20eps",
        help="Output dataset repo id.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete an existing output_root before writing the converted dataset.",
    )
    return parser


def _rename_feature_dict(features: dict[str, Any]) -> dict[str, Any]:
    renamed: dict[str, Any] = {}
    for key, value in features.items():
        renamed[CAMERA_KEY_MAP.get(key, key)] = value
    return renamed


def _rename_stats_dict(stats: dict[str, Any]) -> dict[str, Any]:
    renamed: dict[str, Any] = {}
    for key, value in stats.items():
        renamed[CAMERA_KEY_MAP.get(key, key)] = value
    return renamed


def _rename_column_name(column: str) -> str:
    if column in CAMERA_KEY_MAP:
        return CAMERA_KEY_MAP[column]
    for old_key, new_key in CAMERA_KEY_MAP.items():
        if column.startswith(f"videos/{old_key}/"):
            return column.replace(f"videos/{old_key}/", f"videos/{new_key}/", 1)
        if column.startswith(f"stats/{old_key}/"):
            return column.replace(f"stats/{old_key}/", f"stats/{new_key}/", 1)
    return column


def _copy_and_rename_parquet_tree(src_dir: Path, dst_dir: Path) -> None:
    parquet_paths = sorted(src_dir.glob("chunk-*/file-*.parquet"))
    if not parquet_paths:
        raise FileNotFoundError(f"No parquet files found under {src_dir}")

    for src_path in parquet_paths:
        relative_path = src_path.relative_to(src_dir)
        dst_path = dst_dir / relative_path
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        df = pd.read_parquet(src_path)
        renamed_columns = {column: _rename_column_name(column) for column in df.columns}
        df = df.rename(columns=renamed_columns)
        df.to_parquet(dst_path)


def _copy_videos(src_root: Path, dst_root: Path) -> None:
    for old_key, new_key in CAMERA_KEY_MAP.items():
        src_dir = src_root / "videos" / old_key
        if not src_dir.exists():
            raise FileNotFoundError(f"Missing source video directory: {src_dir}")
        dst_dir = dst_root / "videos" / new_key
        shutil.copytree(src_dir, dst_dir)


def _copy_passthrough_metadata(src_root: Path, dst_root: Path) -> None:
    tasks_path = src_root / "meta" / "tasks.parquet"
    shutil.copy2(tasks_path, dst_root / "meta" / "tasks.parquet")

    subtasks_path = src_root / "meta" / "subtasks.parquet"
    if subtasks_path.exists():
        shutil.copy2(subtasks_path, dst_root / "meta" / "subtasks.parquet")


def _assert_input_dataset(dataset: LeRobotDataset) -> None:
    feature_keys = sorted(dataset.meta.features.keys())
    expected_input_feature_keys = sorted(
        [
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
    )
    if feature_keys != expected_input_feature_keys:
        raise ValueError(f"Unexpected input feature keys: {feature_keys}")
    if dataset.meta.total_episodes != EXPECTED_TOTAL_EPISODES:
        raise ValueError(
            f"Expected total_episodes={EXPECTED_TOTAL_EPISODES}, got {dataset.meta.total_episodes}"
        )
    if dataset.meta.total_frames != EXPECTED_TOTAL_FRAMES:
        raise ValueError(f"Expected total_frames={EXPECTED_TOTAL_FRAMES}, got {dataset.meta.total_frames}")
    if dataset.meta.fps != EXPECTED_FPS:
        raise ValueError(f"Expected fps={EXPECTED_FPS}, got {dataset.meta.fps}")
    if dataset.meta.tasks is None or list(dataset.meta.tasks.index) != [EXPECTED_TASK]:
        raise ValueError(f"Expected single task {EXPECTED_TASK!r}, got {list(dataset.meta.tasks.index)}")


def _rewrite_info(src_root: Path, dst_root: Path, output_repo_id: str) -> None:
    info = load_json(src_root / "meta" / "info.json")
    info["features"] = _rename_feature_dict(info["features"])
    info["total_episodes"] = EXPECTED_TOTAL_EPISODES
    info["total_frames"] = EXPECTED_TOTAL_FRAMES
    info["total_tasks"] = 1
    info["fps"] = EXPECTED_FPS
    write_json(info, dst_root / "meta" / "info.json")

    readme_path = src_root / "README.md"
    if readme_path.exists():
        readme_text = readme_path.read_text()
        readme_text = readme_text.replace(str(src_root.name), output_repo_id.split("/")[-1])
        for old_key, new_key in CAMERA_KEY_MAP.items():
            readme_text = readme_text.replace(old_key, new_key)
        (dst_root / "README.md").write_text(readme_text)


def _rewrite_stats(src_root: Path, dst_root: Path) -> None:
    stats_path = src_root / "meta" / "stats.json"
    if not stats_path.exists():
        return
    stats = load_json(stats_path)
    stats = _rename_stats_dict(stats)
    write_json(stats, dst_root / "meta" / "stats.json")


def _read_data_table(dataset_root: Path) -> pd.DataFrame:
    parquet_paths = sorted((dataset_root / "data").glob("chunk-*/file-*.parquet"))
    if not parquet_paths:
        raise FileNotFoundError(f"No data parquet files found under {dataset_root / 'data'}")
    return pd.concat((pd.read_parquet(path) for path in parquet_paths), ignore_index=True)


def _validate_output_dataset(output_root: Path, output_repo_id: str) -> dict[str, Any]:
    dataset = LeRobotDataset(repo_id=output_repo_id, root=output_root, download_videos=False)
    feature_keys = sorted(dataset.meta.features.keys())
    expected_feature_keys = sorted(EXPECTED_OUTPUT_FEATURE_KEYS)

    if dataset.meta.total_episodes != EXPECTED_TOTAL_EPISODES:
        raise ValueError(
            f"Output total_episodes mismatch: expected {EXPECTED_TOTAL_EPISODES}, got {dataset.meta.total_episodes}"
        )
    if dataset.meta.total_frames != EXPECTED_TOTAL_FRAMES:
        raise ValueError(
            f"Output total_frames mismatch: expected {EXPECTED_TOTAL_FRAMES}, got {dataset.meta.total_frames}"
        )
    if dataset.meta.fps != EXPECTED_FPS:
        raise ValueError(f"Output fps mismatch: expected {EXPECTED_FPS}, got {dataset.meta.fps}")
    if feature_keys != expected_feature_keys:
        raise ValueError(f"Unexpected output feature keys: {feature_keys}")
    for old_key in CAMERA_KEY_MAP:
        if old_key in dataset.meta.features:
            raise ValueError(f"Old camera feature still present in output: {old_key}")
    if dataset.meta.tasks is None or list(dataset.meta.tasks.index) != [EXPECTED_TASK]:
        raise ValueError(f"Expected single task {EXPECTED_TASK!r}, got {list(dataset.meta.tasks.index)}")

    df = _read_data_table(output_root)
    actual_episode_indices = sorted(int(value) for value in df["episode_index"].unique())
    if actual_episode_indices != list(range(EXPECTED_TOTAL_EPISODES)):
        raise ValueError(f"Unexpected episode_index values: {actual_episode_indices}")

    if df["index"].tolist() != list(range(EXPECTED_TOTAL_FRAMES)):
        raise ValueError("Global frame index is not contiguous from 0 to 2399")

    frame_counts: dict[int, int] = {}
    for episode_index, episode_df in df.groupby("episode_index", sort=True):
        episode_df = episode_df.sort_values("frame_index")
        frame_indices = episode_df["frame_index"].tolist()
        if frame_indices != list(range(EXPECTED_FRAMES_PER_EPISODE)):
            raise ValueError(
                f"episode_index={episode_index} has unexpected frame_index values "
                f"{frame_indices[:3]}...{frame_indices[-3:]}"
            )
        frame_counts[int(episode_index)] = len(episode_df)

    for video_key in CAMERA_KEY_MAP.values():
        for episode_index in range(EXPECTED_TOTAL_EPISODES):
            video_path = output_root / dataset.meta.get_video_file_path(episode_index, video_key)
            if not video_path.exists():
                raise FileNotFoundError(
                    f"Missing output video for {video_key} episode_index={episode_index}: {video_path}"
                )

    return {
        "total_episodes": dataset.meta.total_episodes,
        "total_frames": dataset.meta.total_frames,
        "fps": dataset.meta.fps,
        "features": feature_keys,
        "episode_indices": actual_episode_indices,
        "frame_counts_by_episode": frame_counts,
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    input_root = Path(args.input_root)
    output_root = Path(args.output_root)

    if not input_root.exists():
        raise FileNotFoundError(f"Input dataset root does not exist: {input_root}")

    if output_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"{output_root} already exists. Pass --overwrite to replace it.")
        shutil.rmtree(output_root)

    input_dataset = LeRobotDataset(repo_id=input_root.name, root=input_root, download_videos=False)
    _assert_input_dataset(input_dataset)

    output_root.mkdir(parents=True, exist_ok=False)
    (output_root / "meta").mkdir(parents=True, exist_ok=True)
    (output_root / "data").mkdir(parents=True, exist_ok=True)
    (output_root / "videos").mkdir(parents=True, exist_ok=True)

    _rewrite_info(input_root, output_root, args.output_repo_id)
    _rewrite_stats(input_root, output_root)
    _copy_passthrough_metadata(input_root, output_root)
    _copy_and_rename_parquet_tree(input_root / "meta" / "episodes", output_root / "meta" / "episodes")
    _copy_and_rename_parquet_tree(input_root / "data", output_root / "data")
    _copy_videos(input_root, output_root)

    summary = _validate_output_dataset(output_root, args.output_repo_id)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("Validation checks:")
    print(f"  total_episodes: {summary['total_episodes']}")
    print(f"  total_frames: {summary['total_frames']}")
    print(f"  fps: {summary['fps']}")
    print("  features:")
    for feature_name in summary["features"]:
        print(f"    - {feature_name}")
    print("  frame counts per episode:")
    for episode_index, count in summary["frame_counts_by_episode"].items():
        print(f"    - episode_index={episode_index}: frame_count={count}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
