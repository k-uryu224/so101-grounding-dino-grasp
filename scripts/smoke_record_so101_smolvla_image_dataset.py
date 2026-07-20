from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any

import cv2  # type: ignore
import numpy as np

from lerobot.datasets import LeRobotDataset
from lerobot.research.so101_smolvla_grasp_dataset import (
    EXPECTED_CAMERA_ORDER,
    apply_cli_overrides,
    build_dataset_features,
    load_recording_config,
    managed_local_zmq_workers,
    str_to_bool,
    _build_robot_config,
)
from lerobot.robots.utils import make_robot_from_config

LOGGER = logging.getLogger(__name__)

DEFAULT_DATASET_ROOT = Path("results/lerobot_datasets/so101-sponge-block-smolvla-grasp-smoke")
DEFAULT_DATASET_REPO_ID = "k-uryu/so101-sponge-block-smolvla-grasp-smoke"
DEFAULT_REPORT_MD = Path("results/so101_lab/vla_grasp_dataset/mixed_zmq_dataset_smoke_report.md")
DEFAULT_REPORT_JSON = Path("results/so101_lab/vla_grasp_dataset/mixed_zmq_dataset_smoke_report.json")
DEFAULT_EXPORT_DIR = Path("results/so101_lab/vla_grasp_dataset/mixed_zmq_dataset_smoke_exports")
DEFAULT_TASK = "pick up the sponge block"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Robot-free mixed ZMQ smoke recorder for SO101 SmolVLA image datasets."
    )
    parser.add_argument(
        "--config_path",
        default="configs/so101_lab/vla_grasp_dataset/record_sponge_block_v0_mixed_zmq.json",
        help="Path to the mixed_zmq JSON config.",
    )
    parser.add_argument("--dataset_root", default=str(DEFAULT_DATASET_ROOT), help="Smoke dataset output root.")
    parser.add_argument("--dataset_repo_id", default=DEFAULT_DATASET_REPO_ID, help="Smoke dataset repo id.")
    parser.add_argument("--task", default=DEFAULT_TASK, help="Task string stored in each frame.")
    parser.add_argument("--duration_s", type=float, default=2.0, help="How long to capture frames.")
    parser.add_argument("--fps", type=int, default=10, help="Dataset fps for smoke recording.")
    parser.add_argument("--use_videos", type=str_to_bool, default=True, help="Store images as videos.")
    parser.add_argument("--output_report_md", default=str(DEFAULT_REPORT_MD), help="Markdown report path.")
    parser.add_argument("--output_report_json", default=str(DEFAULT_REPORT_JSON), help="JSON report path.")
    parser.add_argument("--export_dir", default=str(DEFAULT_EXPORT_DIR), help="Sample image export directory.")
    parser.add_argument("--overwrite", action="store_true", help="Delete the existing smoke dataset root first.")
    parser.add_argument("--execute", action="store_true", help="Run the smoke recording instead of writing a dry plan.")
    return parser


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_image(path: Path, frame: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if frame.ndim != 3:
        raise ValueError(f"Expected 3D image array, got shape {frame.shape}")
    if frame.shape[0] in {1, 3} and frame.shape[-1] not in {1, 3}:
        frame = np.transpose(frame, (1, 2, 0))
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    rgb_frame = frame
    bgr_frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(path), bgr_frame):
        raise RuntimeError(f"failed to save image to {path}")
    return str(path)


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# SO101 Mixed ZMQ Dataset Smoke Report",
        "",
        f"- execute: `{report['execute']}`",
        f"- robot_connected: `{report['robot_connected']}`",
        f"- recording_success: `{report['recording_success']}`",
        f"- dataset_files_written: `{report['dataset_files_written']}`",
        f"- video_files_written: `{report['video_files_written']}`",
        f"- raw_sample_export_success: `{report['raw_sample_export_success']}`",
        f"- optional_dataset_decode_success: `{report['optional_dataset_decode_success']}`",
        f"- dataset_root: `{report['dataset_root']}`",
        f"- dataset_repo_id: `{report['dataset_repo_id']}`",
        f"- task: `{report['task']}`",
        f"- duration_s: `{report['duration_s']}`",
        f"- fps: `{report['fps']}`",
        "",
        "## Dataset Summary",
        "",
        f"- num_episodes: `{report['num_episodes']}`",
        f"- num_frames: `{report['num_frames']}`",
        f"- camera_keys_present: `{report['camera_keys_present']}`",
        f"- dataset_data_files: `{report['dataset_data_files']}`",
        f"- dataset_video_files: `{report['dataset_video_files']}`",
        "",
        "## Features",
        "",
    ]
    for key in report["feature_keys"]:
        lines.append(f"- `{key}`")
    lines.extend(["", "## Sample Exports", ""])
    for camera_key in EXPECTED_CAMERA_ORDER:
        sample = report["sample_exports"].get(camera_key)
        if sample is None:
            lines.append(f"- `observation.images.{camera_key}` -> `missing`")
        else:
            lines.append(
                f"- `observation.images.{camera_key}` -> `{sample['export_path']}` shape=`{sample['shape']}`"
            )
    lines.extend(["", "## Notes", ""])
    for note in report["notes"]:
        lines.append(f"- {note}")
    return "\n".join(lines) + "\n"


def _write_report(report: dict[str, Any], md_path: Path, json_path: Path) -> None:
    _write_json(json_path, report)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(_render_markdown(report), encoding="utf-8")


def _build_dry_report(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "execute": False,
        "robot_connected": False,
        "recording_success": False,
        "dataset_files_written": False,
        "video_files_written": False,
        "raw_sample_export_success": False,
        "optional_dataset_decode_success": False,
        "dataset_root": args.dataset_root,
        "dataset_repo_id": args.dataset_repo_id,
        "task": args.task,
        "duration_s": args.duration_s,
        "fps": args.fps,
        "num_episodes": 0,
        "num_frames": 0,
        "feature_keys": [],
        "camera_keys_present": [],
        "dataset_data_files": [],
        "dataset_video_files": [],
        "sample_exports": {},
        "optional_dataset_decode_error": None,
        "notes": [
            "This smoke test is designed to keep SO101, leader, follower, and the motor bus disconnected.",
            "It uses mixed_zmq camera mode only: side and wrist from local workers, overhead from remote ZMQ.",
            "Local mixed_zmq workers must use only USB indices 0 and 1, so camera index 3 is never opened.",
            "Run again with --execute to create a short LeRobotDataset episode and export raw sample images.",
        ],
    }


def _make_dummy_vector(feature_spec: dict[str, Any]) -> np.ndarray:
    return np.zeros(tuple(feature_spec["shape"]), dtype=np.float32)


def _export_raw_samples(frames_by_camera: dict[str, np.ndarray], export_dir: Path) -> dict[str, Any]:
    exports: dict[str, Any] = {}
    for camera_key in EXPECTED_CAMERA_ORDER:
        feature_key = f"observation.images.{camera_key}"
        frame_array = np.asarray(frames_by_camera[camera_key])
        export_path = _write_image(export_dir / f"{camera_key}_sample.jpg", frame_array)
        if frame_array.ndim == 3 and frame_array.shape[0] in {1, 3} and frame_array.shape[-1] not in {1, 3}:
            shape = [int(frame_array.shape[1]), int(frame_array.shape[2]), int(frame_array.shape[0])]
        else:
            shape = [int(dim) for dim in frame_array.shape]
        exports[camera_key] = {
            "feature_key": feature_key,
            "export_path": export_path,
            "shape": shape,
        }
    return exports


def _list_relative_files(root: Path, pattern: str) -> list[str]:
    return sorted(str(path.relative_to(root)) for path in root.glob(pattern) if path.is_file())


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.execute:
        report = _build_dry_report(args)
        _write_report(report, Path(args.output_report_md), Path(args.output_report_json))
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    config = apply_cli_overrides(
        load_recording_config(args.config_path),
        task=args.task,
        dataset_root=args.dataset_root,
        dataset_repo_id=args.dataset_repo_id,
        max_episodes=1,
        episode_time_s=max(1, int(round(args.duration_s))),
        dry_run=False,
        schema_check_only=False,
        manual_episode_start=False,
    )

    dataset_root = Path(args.dataset_root)
    if dataset_root.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"{dataset_root} already exists. Pass --overwrite to replace the previous smoke dataset."
            )
        shutil.rmtree(dataset_root)

    robot = make_robot_from_config(_build_robot_config(config.robot))
    dataset_features = build_dataset_features(robot, use_videos=args.use_videos)
    state_feature = dataset_features["observation.state"]
    action_feature = dataset_features["action"]
    total_frames = max(1, int(round(args.duration_s * args.fps)))
    frame_period_s = 1.0 / max(1, args.fps)
    latest_raw_frames: dict[str, np.ndarray] = {}

    dataset = LeRobotDataset.create(
        repo_id=args.dataset_repo_id,
        fps=args.fps,
        root=dataset_root,
        robot_type="camera_only_smoke_test",
        features=dataset_features,
        use_videos=args.use_videos,
        image_writer_threads=3,
    )

    try:
        with managed_local_zmq_workers(config):
            for camera_key in robot.cameras:
                robot.cameras[camera_key].connect()

            for frame_idx in range(total_frames):
                frame_payload: dict[str, Any] = {
                    "observation.state": _make_dummy_vector(state_feature),
                    "action": _make_dummy_vector(action_feature),
                    "task": config.task,
                }
                for camera_key in EXPECTED_CAMERA_ORDER:
                    frame = np.asarray(robot.cameras[camera_key].read())
                    frame_payload[f"observation.images.{camera_key}"] = frame
                    latest_raw_frames[camera_key] = frame.copy()
                dataset.add_frame(frame_payload)
                if frame_idx < total_frames - 1:
                    time.sleep(frame_period_s)

            dataset.save_episode(parallel_encoding=False)
    finally:
        for camera in robot.cameras.values():
            if camera.is_connected:
                camera.disconnect()
        dataset.finalize()

    recorded_dataset = LeRobotDataset(
        args.dataset_repo_id,
        root=dataset_root,
        return_uint8=True,
        download_videos=False,
    )
    sample_exports = _export_raw_samples(latest_raw_frames, Path(args.export_dir))
    optional_dataset_decode_success = False
    optional_dataset_decode_error: str | None = None
    try:
        _ = recorded_dataset[0]
        optional_dataset_decode_success = True
    except Exception as exc:
        optional_dataset_decode_error = str(exc)
    feature_keys = list(recorded_dataset.features.keys())
    camera_keys_present = [key for key in feature_keys if key.startswith("observation.images.")]
    dataset_data_files = _list_relative_files(dataset_root, "data/**/*.parquet")
    dataset_video_files = _list_relative_files(dataset_root, "videos/**/*.mp4")

    report = {
        "execute": True,
        "robot_connected": False,
        "recording_success": True,
        "dataset_files_written": len(dataset_data_files) > 0,
        "video_files_written": len(dataset_video_files) > 0,
        "raw_sample_export_success": len(sample_exports) == len(EXPECTED_CAMERA_ORDER),
        "optional_dataset_decode_success": optional_dataset_decode_success,
        "dataset_root": str(dataset_root),
        "dataset_repo_id": args.dataset_repo_id,
        "task": config.task,
        "duration_s": args.duration_s,
        "fps": args.fps,
        "num_episodes": recorded_dataset.num_episodes,
        "num_frames": recorded_dataset.num_frames,
        "feature_keys": feature_keys,
        "camera_keys_present": camera_keys_present,
        "dataset_data_files": dataset_data_files,
        "dataset_video_files": dataset_video_files,
        "sample_exports": sample_exports,
        "optional_dataset_decode_error": optional_dataset_decode_error,
        "notes": [
            "This smoke test never called robot.connect(), teleop.connect(), or any motor bus connect routine.",
            "The saved LeRobotDataset should contain observation.images.wrist, observation.images.side, and observation.images.overhead.",
            "The sample exports are written directly from raw frames captured during recording, so smoke success does not depend on torchcodec decode.",
            "Dataset decode via recorded_dataset[0] is optional and reported separately.",
            "camera index 3 remains unused because mixed_zmq local workers validate that only indices 0 and 1 can be opened.",
        ],
    }
    _write_report(report, Path(args.output_report_md), Path(args.output_report_json))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
