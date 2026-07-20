from __future__ import annotations

from pathlib import Path
from typing import Any

from lerobot.research import so101_vlm_grounded_dry_run as _impl


def run_so101_vlm_grounded_dry_run(
    *,
    instruction: str,
    target_name: str | None = None,
    max_steps: int = 5,
    confidence_threshold: float = 0.6,
    log_dir: str | Path = _impl.DEFAULT_LOG_DIR,
    image_path: str | Path | None = None,
) -> tuple[dict[str, Any], Path, Path]:
    return _impl.run_so101_vlm_grounded_dry_run(
        instruction=instruction,
        target_name=target_name,
        max_steps=max_steps,
        confidence_threshold=confidence_threshold,
        log_dir=log_dir,
        image_path=image_path,
    )


def run_so101_vlm_grounded_dry_run_cli(argv: list[str] | None = None) -> int:
    return _impl.run_so101_vlm_grounded_dry_run_cli(argv)


if __name__ == "__main__":
    raise SystemExit(run_so101_vlm_grounded_dry_run_cli())
