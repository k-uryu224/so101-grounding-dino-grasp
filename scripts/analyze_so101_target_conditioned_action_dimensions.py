from __future__ import annotations

from pathlib import Path
from typing import Any

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.research import so101_target_conditioned_action_dimension_analysis as _impl


def _sync_dependencies() -> None:
    _impl.LeRobotDataset = LeRobotDataset


def analyze_so101_target_conditioned_action_dimensions(
    *,
    run_dirs: list[str | Path],
    output_dir: str | Path = _impl.DEFAULT_OUTPUT_DIR,
) -> tuple[dict[str, Any], Path, Path]:
    _sync_dependencies()
    return _impl.analyze_so101_target_conditioned_action_dimensions(run_dirs=run_dirs, output_dir=output_dir)


def run_analyze_so101_target_conditioned_action_dimensions(argv: list[str] | None = None) -> int:
    _sync_dependencies()
    return _impl.run_analyze_so101_target_conditioned_action_dimensions(argv)


if __name__ == "__main__":
    raise SystemExit(run_analyze_so101_target_conditioned_action_dimensions())
