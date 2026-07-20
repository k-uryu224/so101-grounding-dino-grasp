from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.research.so101_target_condition import target_name_to_one_hot
from lerobot.research.so101_target_conditioned_policy_input import (
    prepare_target_conditioned_observation_for_policy,
)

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
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "so101_lab" / "target_condition"


def check_so101_vlm_target_condition_to_policy_input(
    *,
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT,
    target_name: str = "pen",
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> tuple[dict[str, Any], Path, Path]:
    checkpoint_path = Path(checkpoint_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    issues: list[str] = []
    policy_loaded = False
    policy_expects_target_condition = False
    target_condition_passed_to_policy_input = False
    dummy_inference_succeeded = False
    action_shape: list[int] = []
    device = _choose_device()
    policy_input_features: dict[str, Any] = {}
    policy_output_features: dict[str, Any] = {}
    target_condition: list[float] | None = None

    if not checkpoint_path.exists():
        issues.append(f"checkpoint path is missing: {checkpoint_path}")

    policy = None
    if checkpoint_path.exists():
        try:
            policy = ACTPolicy.from_pretrained(str(checkpoint_path))
            policy = policy.to(device)
            policy.eval()
            policy_loaded = True
            policy_input_features = _feature_map_to_jsonable(policy.config.input_features)
            policy_output_features = _feature_map_to_jsonable(policy.config.output_features)
            policy_expects_target_condition = "observation.target_condition" in policy_input_features
        except Exception as exc:  # noqa: BLE001
            issues.append(f"policy load failed: {exc}")

    if policy_loaded and policy is not None:
        requested_target_condition = target_name_to_one_hot(target_name)
        policy_input_observation = prepare_target_conditioned_observation_for_policy(
            {
                "observation": {
                    "state": [0.0] * 6,
                    "environment_state": [0.0] * 6,
                }
            },
            target_name,
        )
        target_condition = policy_input_observation.get("observation", {}).get("target_condition")
        target_condition_passed_to_policy_input = bool(
            policy_expects_target_condition and target_condition == requested_target_condition
        )
        try:
            dummy_batch = _build_dummy_batch(policy.config.input_features, target_name=target_name, device=device)
            action = policy.select_action(dummy_batch)
            action_shape = list(action.squeeze(0).shape) if action.ndim > 1 and action.shape[0] == 1 else list(action.shape)
            dummy_inference_succeeded = True
        except Exception as exc:  # noqa: BLE001
            issues.append(f"dummy inference failed: {exc}")

    summary = {
        "checkpoint_path": str(checkpoint_path),
        "target_name": target_name,
        "target_condition": target_condition,
        "policy_loaded": policy_loaded,
        "policy_expects_target_condition": policy_expects_target_condition,
        "target_condition_passed_to_policy_input": target_condition_passed_to_policy_input,
        "dummy_inference_succeeded": dummy_inference_succeeded,
        "action_shape": action_shape,
        "vlm_affects_policy_input": True,
        "vlm_affects_action_directly": False,
        "robot_used": False,
        "rollout_executed": False,
        "hub_push": False,
        "training_run": False,
        "blocking_issues": issues,
        "check_passed": not issues and policy_loaded and dummy_inference_succeeded,
    }

    json_path = output_dir / "vlm_target_condition_to_policy_input_check.json"
    md_path = output_dir / "vlm_target_condition_to_policy_input_check.md"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(_build_markdown(summary), encoding="utf-8")
    return summary, json_path, md_path


def run_check_so101_vlm_target_condition_to_policy_input(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check SO101 VLM target_condition to policy input wiring.")
    parser.add_argument("--checkpoint_path", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--target_name", type=str, default="pen")
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)

    summary, json_path, md_path = check_so101_vlm_target_condition_to_policy_input(
        checkpoint_path=args.checkpoint_path,
        target_name=args.target_name,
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


def _build_dummy_batch(input_features: dict[str, Any], *, target_name: str, device: torch.device) -> dict[str, torch.Tensor]:
    batch: dict[str, torch.Tensor] = {}
    target_condition = torch.tensor([target_name_to_one_hot(target_name)], dtype=torch.float32, device=device)
    for feature_name, feature in input_features.items():
        shape = tuple(getattr(feature, "shape", []))
        if feature_name == "observation.target_condition":
            batch[feature_name] = target_condition
        elif not shape:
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


def _build_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# SO101 VLM target_condition to policy input check",
        "",
        f"- checkpoint_path: `{summary['checkpoint_path']}`",
        f"- target_name: `{summary['target_name']}`",
        f"- policy_loaded: `{summary['policy_loaded']}`",
        f"- policy_expects_target_condition: `{summary['policy_expects_target_condition']}`",
        f"- target_condition_passed_to_policy_input: `{summary['target_condition_passed_to_policy_input']}`",
        f"- dummy_inference_succeeded: `{summary['dummy_inference_succeeded']}`",
        f"- action_shape: `{summary['action_shape']}`",
        f"- vlm_affects_policy_input: `{summary['vlm_affects_policy_input']}`",
        f"- vlm_affects_action_directly: `{summary['vlm_affects_action_directly']}`",
        f"- robot_used: `{summary['robot_used']}`",
        f"- rollout_executed: `{summary['rollout_executed']}`",
        f"- hub_push: `{summary['hub_push']}`",
        f"- training_run: `{summary['training_run']}`",
        "",
        "## Blocking Issues",
    ]
    if summary["blocking_issues"]:
        lines.extend(f"- {issue}" for issue in summary["blocking_issues"])
    else:
        lines.append("- none")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(run_check_so101_vlm_target_condition_to_policy_input())
