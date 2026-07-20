from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Any

import cv2  # type: ignore

from lerobot.cameras.configs import Cv2Backends

LOGGER = logging.getLogger(__name__)

DEFAULT_OUTPUT_DIR = Path("results/so101_lab/vla_grasp_dataset")
DEFAULT_REPORT_JSON = DEFAULT_OUTPUT_DIR / "opencv_multi_camera_diagnosis.json"
DEFAULT_REPORT_MD = DEFAULT_OUTPUT_DIR / "opencv_multi_camera_diagnosis.md"


@dataclass(frozen=True)
class CameraPreset:
    role: str
    index: int
    width: int
    height: int
    fps: int
    warmup_s: float


CAMERA_PRESETS: dict[str, CameraPreset] = {
    "wrist": CameraPreset(role="wrist", index=0, width=640, height=480, fps=5, warmup_s=8.0),
    "side": CameraPreset(role="side", index=1, width=640, height=480, fps=30, warmup_s=3.0),
    "overhead": CameraPreset(role="overhead", index=2, width=640, height=480, fps=30, warmup_s=8.0),
    "wrist_320": CameraPreset(role="wrist", index=0, width=320, height=240, fps=5, warmup_s=8.0),
    "side_320": CameraPreset(role="side", index=1, width=320, height=240, fps=30, warmup_s=3.0),
    "overhead_320": CameraPreset(role="overhead", index=2, width=320, height=240, fps=30, warmup_s=8.0),
    "side_320_lowfps": CameraPreset(role="side", index=1, width=320, height=240, fps=15, warmup_s=3.0),
    "overhead_320_lowfps": CameraPreset(role="overhead", index=2, width=320, height=240, fps=15, warmup_s=8.0),
}

PRESET_GROUPS: dict[str, tuple[str, ...]] = {
    "trio": ("wrist", "side", "overhead"),
    "trio_320": ("wrist_320", "side_320", "overhead_320"),
    "trio_320_lowfps": ("wrist_320", "side_320_lowfps", "overhead_320_lowfps"),
    "wrist_side": ("wrist", "side"),
    "wrist_overhead": ("wrist", "overhead"),
    "side_overhead": ("side", "overhead"),
}


@dataclass
class CameraRunStats:
    role: str
    index: int
    requested_width: int
    requested_height: int
    requested_fps: int
    warmup_s: float
    backend: str
    opened: bool = False
    actual_backend_name: str | None = None
    actual_width: int | None = None
    actual_height: int | None = None
    actual_fps: float | None = None
    frames_ok: int = 0
    frames_failed: int = 0
    first_frame_delay_s: float | None = None
    first_error: str | None = None
    last_error: str | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diagnose concurrent OpenCV camera capture for SO101 without touching LeRobot recording."
    )
    parser.add_argument(
        "--preset",
        choices=sorted(PRESET_GROUPS),
        default="trio",
        help="Camera preset group to test: trio or one of the 2-camera pairs.",
    )
    parser.add_argument(
        "--backend",
        choices=[backend.name for backend in Cv2Backends],
        default="AVFOUNDATION",
        help="OpenCV backend to pass to VideoCapture. AVFOUNDATION is the most relevant on macOS.",
    )
    parser.add_argument("--duration_s", type=float, default=10.0, help="Read-loop duration after warmup.")
    parser.add_argument("--output_json", default=str(DEFAULT_REPORT_JSON), help="Optional JSON report path.")
    parser.add_argument("--output_md", default=str(DEFAULT_REPORT_MD), help="Optional Markdown report path.")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually open cameras and run the diagnosis. Omit for a safe no-hardware dry summary.",
    )
    parser.add_argument(
        "--print_presets",
        action="store_true",
        help="Print preset camera definitions and exit without opening cameras.",
    )
    return parser.parse_args()


def _configure_capture(capture: cv2.VideoCapture, preset: CameraPreset) -> None:
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, float(preset.width))
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, float(preset.height))
    capture.set(cv2.CAP_PROP_FPS, float(preset.fps))


def _capture_worker(
    preset: CameraPreset,
    backend: Cv2Backends,
    duration_s: float,
    stop_event: Event,
    stats: CameraRunStats,
    lock: Lock,
) -> None:
    start_time = time.perf_counter()
    capture = cv2.VideoCapture(preset.index, int(backend))
    try:
        with lock:
            stats.opened = capture.isOpened()
            if stats.opened:
                try:
                    stats.actual_backend_name = capture.getBackendName()
                except Exception:
                    stats.actual_backend_name = backend.name
        if not capture.isOpened():
            with lock:
                stats.first_error = f"failed to open index={preset.index}"
                stats.last_error = stats.first_error
            return

        _configure_capture(capture, preset)
        with lock:
            stats.actual_width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
            stats.actual_height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            stats.actual_fps = float(capture.get(cv2.CAP_PROP_FPS))

        warmup_deadline = time.perf_counter() + preset.warmup_s
        while time.perf_counter() < warmup_deadline and not stop_event.is_set():
            ok, frame = capture.read()
            with lock:
                if ok and frame is not None:
                    stats.frames_ok += 1
                    if stats.first_frame_delay_s is None:
                        stats.first_frame_delay_s = time.perf_counter() - start_time
                else:
                    stats.frames_failed += 1
                    if stats.first_error is None:
                        stats.first_error = "warmup read returned no frame"
                    stats.last_error = "warmup read returned no frame"
            time.sleep(0.02)

        read_deadline = time.perf_counter() + duration_s
        while time.perf_counter() < read_deadline and not stop_event.is_set():
            ok, frame = capture.read()
            with lock:
                if ok and frame is not None:
                    stats.frames_ok += 1
                    if stats.first_frame_delay_s is None:
                        stats.first_frame_delay_s = time.perf_counter() - start_time
                else:
                    stats.frames_failed += 1
                    if stats.first_error is None:
                        stats.first_error = "read returned no frame"
                    stats.last_error = "read returned no frame"
    except Exception as exc:
        with lock:
            if stats.first_error is None:
                stats.first_error = str(exc)
            stats.last_error = str(exc)
    finally:
        capture.release()


def _build_report(
    preset_name: str,
    backend: Cv2Backends,
    duration_s: float,
    selected_presets: list[CameraPreset],
    execute: bool,
    stats: list[CameraRunStats],
) -> dict[str, Any]:
    return {
        "preset": preset_name,
        "backend": backend.name,
        "duration_s": duration_s,
        "execute": execute,
        "selected_cameras": [asdict(preset) for preset in selected_presets],
        "camera_count": len(selected_presets),
        "results": [asdict(stat) for stat in stats],
        "notes": [
            "This script uses fixed SO101 camera presets and never probes camera index 3.",
            "It does not call lerobot-find-cameras and does not mix camera discovery into recording logic.",
            "Use trio and each 2-camera pair to separate bandwidth/back-end issues from recording-layer issues.",
        ],
    }


def _render_report_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# SO101 OpenCV Multi-Camera Diagnosis",
        "",
        f"- preset: `{report['preset']}`",
        f"- backend: `{report['backend']}`",
        f"- duration_s: `{report['duration_s']}`",
        f"- execute: `{report['execute']}`",
        f"- camera_count: `{report['camera_count']}`",
        "",
        "## Selected Cameras",
        "",
    ]
    for preset in report["selected_cameras"]:
        lines.append(
            f"- `{preset['role']}`: index=`{preset['index']}` size=`{preset['width']}x{preset['height']}` "
            f"fps=`{preset['fps']}` warmup_s=`{preset['warmup_s']}`"
        )
    lines.extend(["", "## Results", ""])
    for result in report["results"]:
        lines.append(
            f"- `{result['role']}` open=`{result['opened']}` ok=`{result['frames_ok']}` "
            f"failed=`{result['frames_failed']}` actual_fps=`{result['actual_fps']}` "
            f"first_frame_delay_s=`{result['first_frame_delay_s']}` first_error=`{result['first_error']}`"
        )
    lines.extend(["", "## Notes", ""])
    for note in report["notes"]:
        lines.append(f"- {note}")
    return "\n".join(lines) + "\n"


def _write_report(report: dict[str, Any], output_json: str, output_md: str) -> None:
    json_path = Path(output_json)
    md_path = Path(output_md)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(_render_report_markdown(report), encoding="utf-8")


def _print_presets() -> None:
    payload = {
        "camera_presets": {key: asdict(value) for key, value in CAMERA_PRESETS.items()},
        "preset_groups": PRESET_GROUPS,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()
    if args.print_presets:
        _print_presets()
        return 0

    backend = Cv2Backends[args.backend]
    selected_presets = [CAMERA_PRESETS[role] for role in PRESET_GROUPS[args.preset]]
    stats = [
        CameraRunStats(
            role=preset.role,
            index=preset.index,
            requested_width=preset.width,
            requested_height=preset.height,
            requested_fps=preset.fps,
            warmup_s=preset.warmup_s,
            backend=backend.name,
        )
        for preset in selected_presets
    ]

    if args.execute:
        LOGGER.info("Running camera diagnosis preset=%s backend=%s", args.preset, backend.name)
        stop_event = Event()
        lock = Lock()
        threads: list[Thread] = []
        try:
            for preset, stat in zip(selected_presets, stats, strict=True):
                thread = Thread(
                    target=_capture_worker,
                    args=(preset, backend, args.duration_s, stop_event, stat, lock),
                    name=f"diag_{preset.role}",
                )
                thread.daemon = True
                thread.start()
                threads.append(thread)
            for thread in threads:
                thread.join()
        finally:
            stop_event.set()
    else:
        LOGGER.info("Dry summary only. Use --execute to run hardware diagnosis.")

    report = _build_report(args.preset, backend, args.duration_s, selected_presets, args.execute, stats)
    _write_report(report, args.output_json, args.output_md)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
