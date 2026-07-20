from __future__ import annotations

import argparse
import json
import logging

from lerobot.research.so101_smolvla_grasp_dataset import (
    DEFAULT_IMAGE_ONLY_OUTPUT_DIR,
    DEFAULT_IMAGE_ONLY_REPORT_JSON,
    DEFAULT_IMAGE_ONLY_REPORT_MD,
    apply_cli_overrides,
    load_recording_config,
    run_image_only_check,
    str_to_bool,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Image-only checker for the SO101 SmolVLA recorder, including mixed_zmq camera mode."
    )
    parser.add_argument(
        "--config_path",
        default="configs/so101_lab/vla_grasp_dataset/record_sponge_block_v0_mixed_zmq.json",
        help="Path to the JSON config for the image-only camera check.",
    )
    parser.add_argument("--task", default=None, help="Optional task string override.")
    parser.add_argument("--dataset_root", default=None, help="Optional dataset root override.")
    parser.add_argument("--dataset_repo_id", default=None, help="Optional dataset repo_id override.")
    parser.add_argument("--dry_run", type=str_to_bool, default=True, help="Kept for explicit safety messaging.")
    parser.add_argument(
        "--schema_check_only",
        type=str_to_bool,
        default=False,
        help="Set false for image-only checks so cameras can be read without recording.",
    )
    parser.add_argument(
        "--output_dir",
        default=str(DEFAULT_IMAGE_ONLY_OUTPUT_DIR),
        help="Directory where one image per dataset key will be saved.",
    )
    parser.add_argument(
        "--output_json",
        default=str(DEFAULT_IMAGE_ONLY_REPORT_JSON),
        help="Image-only report JSON output path.",
    )
    parser.add_argument(
        "--output_md",
        default=str(DEFAULT_IMAGE_ONLY_REPORT_MD),
        help="Image-only report Markdown output path.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    config = apply_cli_overrides(
        load_recording_config(args.config_path),
        task=args.task,
        dataset_root=args.dataset_root,
        dataset_repo_id=args.dataset_repo_id,
        max_episodes=None,
        episode_time_s=None,
        dry_run=args.dry_run,
        schema_check_only=args.schema_check_only,
        manual_episode_start=None,
    )
    report = run_image_only_check(
        config,
        output_dir=args.output_dir,
        output_json=args.output_json,
        output_md=args.output_md,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
