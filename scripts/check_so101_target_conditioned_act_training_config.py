from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from lerobot.research.so101_target_condition import TARGET_NAMES, target_name_to_one_hot

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "so101_lab" / "target_condition"
DEFAULT_STATE_ONLY_OUTPUT_DIR = REPO_ROOT / "results" / "so101_lab" / "act_train" / "object_target_grasp_v1_10demo_act_200step_run"


def check_so101_target_conditioned_act_training_config(
    *,
    dataset_root: str | Path,
    train_config: str | Path,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> tuple[dict[str, Any], Path, Path]:
    dataset_root = Path(dataset_root)
    train_config = Path(train_config)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config_payload = _read_json(train_config)
    info_path = dataset_root / "meta" / "info.json"
    info_payload = _read_json(info_path)

    target_condition_feature = info_payload.get("features", {}).get("observation.target_condition")
    expected_target_condition = config_payload.get("policy_input_features", {}).get("observation.target_condition", {})
    target_condition_column_values = _read_target_condition_column(dataset_root)
    one_hot_values = {tuple(value) for value in target_condition_column_values}
    allowed_values = {tuple(target_name_to_one_hot(name)) for name in TARGET_NAMES}

    issues: list[str] = []
    if not dataset_root.exists():
        issues.append("target-conditioned dataset root is missing")
    if not target_condition_feature:
        issues.append("observation.target_condition is missing from dataset features")
    elif list(target_condition_feature.get("shape", [])) != [2]:
        issues.append("observation.target_condition feature shape is not [2]")
    if list(expected_target_condition.get("shape", [])) != [2]:
        issues.append("training config target_condition shape is not [2]")
    if one_hot_values - allowed_values:
        issues.append("dataset contains target_condition values outside the pen/white_box one-hot space")
    if list(info_payload.get("features", {}).get("observation.state", {}).get("shape", [])) != [6]:
        issues.append("observation.state shape is not [6]")
    if list(info_payload.get("features", {}).get("observation.environment_state", {}).get("shape", [])) != [6]:
        issues.append("observation.environment_state shape is not [6]")
    if list(info_payload.get("features", {}).get("action", {}).get("shape", [])) != [6]:
        issues.append("action shape is not [6]")

    state_only_output_dir = Path(DEFAULT_STATE_ONLY_OUTPUT_DIR)
    training_output_dir = Path(config_payload.get("training_output_dir", config_payload.get("output_dir", "")))
    if training_output_dir == state_only_output_dir:
        issues.append("training output dir must differ from the state-only checkpoint run directory")

    summary = {
        "dataset_root": str(dataset_root),
        "train_config_path": str(train_config),
        "training_output_dir": str(training_output_dir),
        "target_condition_feature_exists": bool(target_condition_feature),
        "target_condition_feature_shape": list(target_condition_feature.get("shape", [])) if target_condition_feature else [],
        "target_condition_allowed_values": [list(value) for value in sorted(allowed_values)],
        "target_condition_observed_values": [list(value) for value in sorted(one_hot_values)],
        "action_shape": list(info_payload.get("features", {}).get("action", {}).get("shape", [])),
        "observation_state_shape": list(info_payload.get("features", {}).get("observation.state", {}).get("shape", [])),
        "observation_environment_state_shape": list(info_payload.get("features", {}).get("observation.environment_state", {}).get("shape", [])),
        "target_condition_value_check_passed": not bool(one_hot_values - allowed_values),
        "training_output_path_distinct_from_state_only": training_output_dir != state_only_output_dir,
        "label_normalization_note": "task text may mention eraser, but the target label space is normalized to pen / white_box.",
        "blocking_issues": issues,
        "feature_check_passed": not issues,
    }

    json_path = output_dir / "target_conditioned_training_config_check.json"
    md_path = output_dir / "target_conditioned_training_config_check.md"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(_build_markdown(summary), encoding="utf-8")
    return summary, json_path, md_path


def run_check_so101_target_conditioned_act_training_config(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the SO101 target-conditioned ACT training config against the dataset schema.")
    parser.add_argument("--dataset_root", type=Path, required=True)
    parser.add_argument("--train_config", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)

    summary, json_path, md_path = check_so101_target_conditioned_act_training_config(
        dataset_root=args.dataset_root,
        train_config=args.train_config,
        output_dir=args.output_dir,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json_path)
    print(md_path)
    return 0 if summary["feature_check_passed"] else 1


def _read_target_condition_column(dataset_root: Path) -> list[list[float]]:
    values: list[list[float]] = []
    for parquet_path in sorted((dataset_root / "data").glob("**/*.parquet")):
        table = pq.read_table(parquet_path, columns=["observation.target_condition"])
        column = table.column("observation.target_condition").to_pylist()
        for value in column:
            if isinstance(value, list):
                values.append([float(item) for item in value])
    return values


def _build_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# SO101 target-conditioned ACT training config check",
        "",
        f"- dataset_root: `{summary['dataset_root']}`",
        f"- train_config_path: `{summary['train_config_path']}`",
        f"- training_output_dir: `{summary['training_output_dir']}`",
        f"- target_condition_feature_exists: `{summary['target_condition_feature_exists']}`",
        f"- target_condition_feature_shape: `{summary['target_condition_feature_shape']}`",
        f"- action_shape: `{summary['action_shape']}`",
        f"- observation_state_shape: `{summary['observation_state_shape']}`",
        f"- observation_environment_state_shape: `{summary['observation_environment_state_shape']}`",
        f"- target_condition_value_check_passed: `{summary['target_condition_value_check_passed']}`",
        f"- training_output_path_distinct_from_state_only: `{summary['training_output_path_distinct_from_state_only']}`",
        f"- feature_check_passed: `{summary['feature_check_passed']}`",
        "",
        "## Note",
        summary["label_normalization_note"],
        "",
        "## Blocking Issues",
    ]
    if summary["blocking_issues"]:
        lines.extend(f"- {issue}" for issue in summary["blocking_issues"])
    else:
        lines.append("- none")
    return "\n".join(lines) + "\n"


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


if __name__ == "__main__":
    raise SystemExit(run_check_so101_target_conditioned_act_training_config())
