from __future__ import annotations

import argparse
import json
from pathlib import Path

from lerobot.research.so101_vlm_primitive_motion import (
    DEFAULT_TARGET_PROFILES_PATH,
    _annotate_side_gap_debug_image,
    _estimate_side_gap_from_image,
    _resolve_target_profile,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Debug the frozen experimental side-gap target/tip detection on a saved side image."
    )
    parser.add_argument("--image-path", required=True)
    parser.add_argument("--target-profile", default="blue_marked_sponge")
    parser.add_argument("--target-profiles-path", default=str(DEFAULT_TARGET_PROFILES_PATH))
    parser.add_argument("--side-gap-target-detection", default="blue_sponge_marker")
    parser.add_argument("--side-gap-target-roi", default="")
    parser.add_argument("--side-gap-horizontal-margin-px", type=float, default=40.0)
    parser.add_argument("--side-gap-blue-min-area", type=float, default=50.0)
    parser.add_argument("--side-gap-blue-max-area", type=float, default=20000.0)
    parser.add_argument("--side-gap-gripper-tip-detection", default="red_marker")
    parser.add_argument("--side-gap-debug-white-tip-shape", default="false")
    parser.add_argument("--side-gap-red-marker-min-area", type=float, default=20.0)
    parser.add_argument("--side-gap-red-marker-max-area", type=float, default=3000.0)
    parser.add_argument("--side-gap-red-marker-max-above-target-px", type=float, default=220.0)
    parser.add_argument("--side-gap-red-marker-max-below-target-px", type=float, default=80.0)
    parser.add_argument("--output-path", required=True)
    args = parser.parse_args(argv)

    target_profile = _resolve_target_profile(args.target_profile, config_path=args.target_profiles_path)
    observation = _estimate_side_gap_from_image(
        Path(args.image_path),
        target_profile=target_profile,
        side_gap_target_detection=args.side_gap_target_detection,
        side_gap_target_roi=args.side_gap_target_roi,
        side_gap_horizontal_margin_px=args.side_gap_horizontal_margin_px,
        side_gap_blue_min_area=args.side_gap_blue_min_area,
        side_gap_blue_max_area=args.side_gap_blue_max_area,
        gripper_tip_detection=args.side_gap_gripper_tip_detection,
        debug_white_tip_shape=str(args.side_gap_debug_white_tip_shape).strip().lower() in {"1", "true", "yes", "y", "on"},
        red_marker_min_area=args.side_gap_red_marker_min_area,
        red_marker_max_area=args.side_gap_red_marker_max_area,
        red_marker_max_above_target_px=args.side_gap_red_marker_max_above_target_px,
        red_marker_max_below_target_px=args.side_gap_red_marker_max_below_target_px,
        previous_gripper_tip_center_xy=None,
    )
    _annotate_side_gap_debug_image(
        image_path=args.image_path,
        debug_image_path=args.output_path,
        observation=observation,
        selected_lower_primitive="",
        stop_reason="",
    )
    payload = dict(observation)
    payload["image_path"] = str(args.image_path)
    payload["output_path"] = str(args.output_path)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
