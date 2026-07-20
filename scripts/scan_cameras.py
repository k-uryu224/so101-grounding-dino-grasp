from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from lerobot.research.robot_camera import OpenCVCameraCapture


@dataclass
class CameraScanRow:
    camera_index: int
    opened: bool
    read_success: bool
    frame_shape: str
    width: int
    height: int
    preview_image_path: str
    diagnostics_json: str
    error_message: str


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scan OpenCV camera indices and save preview images with diagnostics.")
    parser.add_argument("--max-index", type=int, default=4)
    parser.add_argument("--save-preview", default="true")
    parser.add_argument("--out-dir", type=Path, default=Path("results/camera_scan"))
    parser.add_argument("--auto-exposure", type=float, default=None)
    parser.add_argument("--exposure", type=float, default=None)
    parser.add_argument("--brightness", type=float, default=None)
    parser.add_argument("--contrast", type=float, default=None)
    parser.add_argument("--focus", type=float, default=None)
    parser.add_argument("--auto-focus", type=float, default=None)
    parser.add_argument("--white-balance-blue-u", type=float, default=None)
    parser.add_argument("--warmup-frames", type=int, default=10)
    parser.add_argument("--capture-delay-sec", type=float, default=0.05)
    args = parser.parse_args(argv)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    save_preview = str(args.save_preview).strip().lower() in {"1", "true", "yes", "y", "on"}
    rows: list[CameraScanRow] = []

    for camera_index in range(args.max_index + 1):
        preview_path = out_dir / f"camera_{camera_index}_preview.png"
        opened = False
        read_success = False
        frame_shape = ""
        width = 0
        height = 0
        diagnostics_json = ""
        error_message = ""
        try:
            camera = OpenCVCameraCapture(
                device_index=camera_index,
                camera_role="scan",
                auto_exposure=args.auto_exposure,
                exposure=args.exposure,
                brightness=args.brightness,
                contrast=args.contrast,
                focus=args.focus,
                auto_focus=args.auto_focus,
                white_balance_blue_u=args.white_balance_blue_u,
                warmup_frames=args.warmup_frames,
                capture_delay_sec=args.capture_delay_sec,
            )
            frame = camera.capture_frame()
            opened = True
            read_success = True
            height = int(frame.shape[0])
            width = int(frame.shape[1])
            frame_shape = "x".join(str(dim) for dim in frame.shape)
            diagnostics_json = json.dumps(camera.diagnostics(), ensure_ascii=False, sort_keys=True)
            if save_preview:
                camera.capture(str(preview_path))
                diagnostics_json = json.dumps(camera.diagnostics(), ensure_ascii=False, sort_keys=True)
        except Exception as exc:  # noqa: BLE001
            error_message = str(exc)

        rows.append(
            CameraScanRow(
                camera_index=camera_index,
                opened=opened,
                read_success=read_success,
                frame_shape=frame_shape,
                width=width,
                height=height,
                preview_image_path=str(preview_path) if save_preview and read_success else "",
                diagnostics_json=diagnostics_json,
                error_message=error_message,
            )
        )

    csv_path = out_dir / "camera_scan.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(rows[0]).keys()) if rows else list(CameraScanRow.__dataclass_fields__.keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))
    print(csv_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
