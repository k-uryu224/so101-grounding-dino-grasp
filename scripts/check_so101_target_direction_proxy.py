from __future__ import annotations

from pathlib import Path
from typing import Any

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.research import so101_target_direction_proxy as _impl


def _sync_dependencies() -> None:
    _impl.LeRobotDataset = LeRobotDataset


def check_so101_target_direction_proxy(
    *,
    run_dirs: list[str | Path],
    direction_labels: str | Path = _impl.DEFAULT_DIRECTION_LABELS,
    output_dir: str | Path = _impl.DEFAULT_OUTPUT_DIR,
) -> tuple[dict[str, Any], Path, Path]:
    _sync_dependencies()
    return _impl.check_so101_target_direction_proxy(
        run_dirs=run_dirs,
        direction_labels=direction_labels,
        output_dir=output_dir,
    )


def run_check_so101_target_direction_proxy(argv: list[str] | None = None) -> int:
    _sync_dependencies()
    return _impl.run_check_so101_target_direction_proxy(argv)


if __name__ == "__main__":
    raise SystemExit(run_check_so101_target_direction_proxy())
