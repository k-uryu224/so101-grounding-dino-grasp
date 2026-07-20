from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
DEFAULT_OLLAMA_ENDPOINT = "http://localhost:11434/api/chat"
DEFAULT_VLM_MODEL = "llava:latest"
DEFAULT_OLLAMA_ENDPOINT_ENV = "SO101_VLM_ENDPOINT"
DEFAULT_VLM_MODEL_ENV = "SO101_VLM_MODEL"


def build_task_instruction(target_name: str) -> str:
    if target_name == "pen":
        return "Grasp the pen."
    if target_name == "white_box":
        return "Grasp the white box."
    return f"Grasp the {target_name}."


def build_batch_eval_config_from_images(
    *,
    image_dir: Path,
    targets: list[str],
    limit_per_target: int,
    output_path: Path,
) -> dict[str, Any]:
    image_dir = Path(image_dir)
    samples: list[dict[str, Any]] = []

    for target_name in targets:
        target_images: list[Path] = []
        for path in image_dir.iterdir():
            if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            if target_name not in path.stem:
                continue
            target_images.append(path)
        target_images.sort(key=lambda path: path.stat().st_mtime, reverse=True)
        for image_path in target_images[:limit_per_target]:
            samples.append(
                {
                    "sample_id": image_path.stem,
                    "task_instruction": build_task_instruction(target_name),
                    "target_name": target_name,
                    "image_path": str(image_path),
                }
            )

    config = {
        "config_name": output_path.stem,
        "vlm_backend": "pasaana",
        "ollama_endpoint_env": DEFAULT_OLLAMA_ENDPOINT_ENV,
        "vlm_model_env": DEFAULT_VLM_MODEL_ENV,
        "default_ollama_endpoint": DEFAULT_OLLAMA_ENDPOINT,
        "default_vlm_model": DEFAULT_VLM_MODEL,
        "generated_at": datetime.now().isoformat(),
        "image_dir": str(image_dir),
        "targets": targets,
        "limit_per_target": limit_per_target,
        "samples": samples,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    return config


def run_build_so101_vlm_batch_eval_config_from_images(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a SO101 VLM batch eval config from saved images.")
    parser.add_argument("--image_dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--targets", nargs="+", required=True)
    parser.add_argument("--limit_per_target", type=int, default=2)
    args = parser.parse_args(argv)

    config = build_batch_eval_config_from_images(
        image_dir=args.image_dir,
        targets=[str(target) for target in args.targets],
        limit_per_target=max(1, args.limit_per_target),
        output_path=args.output,
    )
    print(json.dumps(config, ensure_ascii=False, indent=2))
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_build_so101_vlm_batch_eval_config_from_images())
