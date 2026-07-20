from __future__ import annotations

from pathlib import Path
from typing import Any

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.research import so101_target_condition_action_divergence as _impl


def _sync_dependencies() -> None:
    _impl.LeRobotDataset = LeRobotDataset
    _impl.ACTPolicy = ACTPolicy


def check_so101_target_condition_action_divergence(
    *,
    checkpoint_path: str | Path = _impl.DEFAULT_CHECKPOINT,
    dataset_root: str | Path = _impl.DEFAULT_DATASET_ROOT,
    output_dir: str | Path = _impl.DEFAULT_OUTPUT_DIR,
    num_samples: int = 10,
) -> tuple[dict[str, Any], Path, Path]:
    _sync_dependencies()
    return _impl.check_so101_target_condition_action_divergence(
        checkpoint_path=checkpoint_path,
        dataset_root=dataset_root,
        output_dir=output_dir,
        num_samples=num_samples,
    )


def run_check_so101_target_condition_action_divergence(argv: list[str] | None = None) -> int:
    _sync_dependencies()
    return _impl.run_check_so101_target_condition_action_divergence(argv)


if __name__ == "__main__":
    raise SystemExit(run_check_so101_target_condition_action_divergence())
