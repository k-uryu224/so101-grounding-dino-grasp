from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from lerobot.research.so101_act_rollout_adapter import rollout_adapter_report

DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parents[1]
    / "configs"
    / "so101_lab"
    / "rollout"
    / "act_object_target_grasp_v1_10demo_200step_safety_rollout.json"
)


def run_check_so101_act_rollout_observation_adapter(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the SO101 ACT rollout observation adapter.")
    parser.add_argument("--config-path", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args(argv)

    config_path = Path(args.config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Safety rollout config not found: {config_path}")

    config_payload = json.loads(config_path.read_text(encoding="utf-8"))
    sample_observation = {
        "observation.state": np.zeros(6, dtype=np.float32),
    }
    expected_keys = config_payload.get("policy", {}).get(
        "input_features",
        ["observation.state", "observation.environment_state"],
    )
    report = rollout_adapter_report(sample_observation, expected_keys)
    report["config_path"] = str(config_path)
    report["status"] = "success" if not report["missing_keys"] else "blocked"
    report["expected_keys"] = list(expected_keys)

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "success" else 1


if __name__ == "__main__":
    raise SystemExit(run_check_so101_act_rollout_observation_adapter())
