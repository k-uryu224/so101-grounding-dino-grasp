from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from lerobot.policies.act.modeling_act import ACTPolicy

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CHECKPOINT = (
    REPO_ROOT
    / "results"
    / "so101_lab"
    / "act_train"
    / "object_target_grasp_v1_10demo_target_conditioned_act_200step_run"
    / "checkpoints"
    / "000200"
    / "pretrained_model"
)
DEFAULT_ROLLOUT_CONFIG = (
    REPO_ROOT
    / "configs"
    / "so101_lab"
    / "rollout"
    / "act_target_conditioned_object_target_grasp_v1_10demo_200step_safety_rollout.json"
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "so101_lab" / "target_condition"


def generate_so101_target_conditioned_act_checkpoint_check(
    *,
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT,
    rollout_config: str | Path = DEFAULT_ROLLOUT_CONFIG,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> tuple[dict[str, Any], Path, Path]:
    checkpoint_path = Path(checkpoint_path)
    rollout_config = Path(rollout_config)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    issues: list[str] = []
    policy_loaded = False
    dummy_inference_status = "not_attempted"
    policy_class = ""
    device = _choose_device()
    loaded_policy_input_features: dict[str, dict[str, Any]] = {}
    loaded_policy_output_features: dict[str, dict[str, Any]] = {}
    dummy_action_shape: list[int] = []

    config_payload = _read_json(rollout_config)
    policy_config = config_payload.get("policy", {}) if isinstance(config_payload, dict) else {}
    policy_input_features = policy_config.get("input_features", {})
    policy_output_features = policy_config.get("output_features", {})
    if not checkpoint_path.exists():
        issues.append(f"checkpoint path is missing: {checkpoint_path}")
    if not rollout_config.exists():
        issues.append(f"rollout config is missing: {rollout_config}")
    if "observation.target_condition" not in policy_input_features:
        issues.append("rollout config does not include observation.target_condition in policy.input_features")
    else:
        target_shape = list(policy_input_features.get("observation.target_condition", {}).get("shape", []))
        if target_shape != [2]:
            issues.append("target_condition shape is not [2]")
    action_shape = list(policy_output_features.get("action", {}).get("shape", [])) if isinstance(policy_output_features, dict) else []
    if action_shape != [6]:
        issues.append("action shape is not [6]")

    if checkpoint_path.exists() and rollout_config.exists() and not issues:
        try:
            policy = ACTPolicy.from_pretrained(str(checkpoint_path))
            policy = policy.to(device)
            policy.eval()
            policy_loaded = True
            policy_class = policy.__class__.__name__
            loaded_policy_input_features = _feature_map_to_jsonable(policy.config.input_features)
            loaded_policy_output_features = _feature_map_to_jsonable(policy.config.output_features)
            dummy_batch = _build_dummy_batch(policy.config.input_features, device=device)
            dummy_action = policy.select_action(dummy_batch)
            dummy_action_shape = list(dummy_action.shape)
            dummy_inference_status = "success"
        except Exception as exc:  # noqa: BLE001
            issues.append(f"policy load or dummy inference failed: {exc}")
            dummy_inference_status = "failed"
    elif issues:
        dummy_inference_status = "blocked"

    summary = {
        "checkpoint_path": str(checkpoint_path),
        "rollout_config": str(rollout_config),
        "policy_loaded": policy_loaded,
        "policy_class": policy_class,
        "uses_target_condition": "observation.target_condition" in policy_input_features,
        "target_condition_shape": list(policy_input_features.get("observation.target_condition", {}).get("shape", []))
        if isinstance(policy_input_features, dict)
        else [],
        "action_shape": action_shape,
        "device": str(device),
        "robot_used": False,
        "rollout_executed": False,
        "hub_push": False,
        "state_only_checkpoint_modified": False,
        "dummy_inference_status": dummy_inference_status,
        "dummy_action_shape": dummy_action_shape,
        "policy_input_features": loaded_policy_input_features or policy_input_features,
        "policy_output_features": loaded_policy_output_features or policy_output_features,
        "blocking_issues": issues,
        "check_passed": not issues and policy_loaded,
    }

    json_path = output_dir / "target_conditioned_act_checkpoint_check.json"
    md_path = output_dir / "target_conditioned_act_checkpoint_check.md"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(_build_markdown(summary), encoding="utf-8")
    return summary, json_path, md_path


def run_check_so101_target_conditioned_act_checkpoint(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the SO101 target-conditioned ACT checkpoint.")
    parser.add_argument("--checkpoint_path", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--rollout_config", type=Path, default=DEFAULT_ROLLOUT_CONFIG)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)

    summary, json_path, md_path = generate_so101_target_conditioned_act_checkpoint_check(
        checkpoint_path=args.checkpoint_path,
        rollout_config=args.rollout_config,
        output_dir=args.output_dir,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json_path)
    print(md_path)
    return 0 if summary["check_passed"] else 1


def _choose_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _build_dummy_batch(input_features: dict[str, Any], *, device: torch.device) -> dict[str, torch.Tensor]:
    batch: dict[str, torch.Tensor] = {}
    for feature_name, feature in input_features.items():
        shape = tuple(getattr(feature, "shape", []))
        if not shape:
            batch[feature_name] = torch.zeros((1,), device=device)
        else:
            batch[feature_name] = torch.zeros((1, *shape), device=device)
    return batch


def _feature_map_to_jsonable(feature_map: dict[str, Any]) -> dict[str, dict[str, Any]]:
    jsonable: dict[str, dict[str, Any]] = {}
    for name, feature in feature_map.items():
        jsonable[name] = {
            "type": str(getattr(feature, "type", "")),
            "shape": list(getattr(feature, "shape", [])),
        }
    return jsonable


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _build_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# SO101 target-conditioned ACT checkpoint check",
        "",
        f"- checkpoint_path: `{summary['checkpoint_path']}`",
        f"- rollout_config: `{summary['rollout_config']}`",
        f"- policy_loaded: `{summary['policy_loaded']}`",
        f"- policy_class: `{summary['policy_class']}`",
        f"- uses_target_condition: `{summary['uses_target_condition']}`",
        f"- target_condition_shape: `{summary['target_condition_shape']}`",
        f"- action_shape: `{summary['action_shape']}`",
        f"- device: `{summary['device']}`",
        f"- robot_used: `{summary['robot_used']}`",
        f"- rollout_executed: `{summary['rollout_executed']}`",
        f"- hub_push: `{summary['hub_push']}`",
        f"- state_only_checkpoint_modified: `{summary['state_only_checkpoint_modified']}`",
        f"- dummy_inference_status: `{summary['dummy_inference_status']}`",
        f"- dummy_action_shape: `{summary['dummy_action_shape']}`",
        "",
        "## Blocking Issues",
    ]
    if summary["blocking_issues"]:
        lines.extend(f"- {issue}" for issue in summary["blocking_issues"])
    else:
        lines.append("- none")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(run_check_so101_target_conditioned_act_checkpoint())
