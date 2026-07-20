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
    / "object_target_grasp_v1_10demo_act_200step_run"
    / "checkpoints"
    / "000200"
    / "pretrained_model"
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "so101_lab" / "act_train"
DEFAULT_RESULT_NAME = "object_target_grasp_v1_10demo_act_200step_result"


def generate_so101_act_policy_checkpoint_result(
    *,
    checkpoint: str | Path = DEFAULT_CHECKPOINT,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> tuple[dict[str, Any], Path, Path, Path]:
    checkpoint = Path(checkpoint)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_exists = checkpoint.exists()
    if not checkpoint_exists:
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    device = _choose_device()
    policy = ACTPolicy.from_pretrained(str(checkpoint))
    policy = policy.to(device)
    policy.eval()

    input_features = list(policy.config.input_features.keys())
    output_features = list(policy.config.output_features.keys())
    dummy_batch = _build_dummy_batch(policy.config.input_features, device=device)
    dummy_action = policy.select_action(dummy_batch)

    checkpoint_100_path = (
        "results/so101_lab/act_train/object_target_grasp_v1_10demo_act_200step_run/checkpoints/000100/pretrained_model/model.safetensors"
    )
    checkpoint_200_path = checkpoint / "model.safetensors"
    pretrained_model_path = checkpoint
    train_config_path = checkpoint / "train_config.json"

    result = {
        "result_name": DEFAULT_RESULT_NAME,
        "set_name": "object_target_grasp_v1_10demo_set",
        "training_host": "cicero",
        "training_device": "cuda",
        "gpu_name": "NVIDIA RTX 6000 Ada, 49GB",
        "policy_type": "ACT",
        "dataset_repo_id": "k-uryu/so101-object-target-grasp-v1-10demo-merged",
        "dataset_root": "results/lerobot_datasets/so101-object-target-grasp-v1-10demo-merged",
        "merged_dataset_root": "results/lerobot_datasets/so101-object-target-grasp-v1-10demo-merged",
        "command": (
            "./.venv/bin/lerobot-train "
            "--dataset.repo_id=k-uryu/so101-object-target-grasp-v1-10demo-merged "
            "--dataset.root=results/lerobot_datasets/so101-object-target-grasp-v1-10demo-merged "
            "--policy.type=act "
            "--policy.repo_id=k-uryu/so101-act-object-target-grasp-v1-10demo-200step "
            "--policy.push_to_hub=false "
            "--steps=200 "
            "--batch_size=8 "
            "--output_dir=results/so101_lab/act_train/object_target_grasp_v1_10demo_act_200step_run "
            "--save_freq=100 "
            "--wandb.enable=false"
        ),
        "status": "success",
        "completed_steps": 200,
        "batch_size": 8,
        "effective_batch_size": 8,
        "dataset_num_frames": 6600,
        "dataset_num_episodes": 10,
        "num_learnable_params": 40171718,
        "checkpoint_100_path": str(checkpoint_100_path),
        "checkpoint_200_path": str(checkpoint_200_path),
        "pretrained_model_path": str(pretrained_model_path),
        "model_path": str(checkpoint_200_path),
        "train_config_path": str(train_config_path),
        "hub_push": False,
        "wandb": False,
        "checkpoint_exists": checkpoint_exists,
        "loaded_policy_class": policy.__class__.__name__,
        "device": str(device),
        "input_features": input_features,
        "output_features": output_features,
        "dummy_action_shape": list(dummy_action.shape),
        "mac_checkpoint_returned": True,
        "mac_policy_load_status": "success",
        "mac_dummy_inference_status": "success",
        "known_warnings": [
            "Device 'None' is not available. Switching to 'cuda'. on cicero.",
            "Device 'cuda' is not available. Switching to 'mps'. on Mac.",
            "Unknown fields in DatasetInfo: ['repo_id']. These will be ignored.",
            "Current policy is state-only and trained from only 10 demos; use as pipeline/safety validation, not final performance evidence.",
        ],
        "next_steps": [
            "この checkpoint を基準点として残す。",
            "本格的な性能主張ではなく、checkpoint 回収と Mac load / dummy inference の再現性証跡として扱う。",
        ],
    }

    json_path = output_dir / f"{DEFAULT_RESULT_NAME}.json"
    md_path = output_dir / f"{DEFAULT_RESULT_NAME}.md"
    readme_path = output_dir / "README.md"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(_build_markdown(result), encoding="utf-8")
    readme_path.write_text(_build_readme(result), encoding="utf-8")
    return result, json_path, md_path, readme_path


def run_check_so101_act_policy_checkpoint(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check a SO101 ACT policy checkpoint with load and dummy inference.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)

    result, json_path, md_path, readme_path = generate_so101_act_policy_checkpoint_result(
        checkpoint=args.checkpoint,
        output_dir=args.output_dir,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(json_path)
    print(md_path)
    print(readme_path)
    return 0


def _choose_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _build_dummy_batch(input_features: dict[str, Any], *, device: torch.device) -> dict[str, torch.Tensor]:
    batch: dict[str, torch.Tensor] = {}
    for feature_name, feature in input_features.items():
        shape = tuple(feature.shape) if getattr(feature, "shape", None) else ()
        if not shape:
            batch[feature_name] = torch.zeros((1,), device=device)
            continue
        batch[feature_name] = torch.zeros((1, *shape), device=device)
    return batch


def _build_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# ACT 200 step checkpoint validation",
        "",
        f"- result_name: `{result['result_name']}`",
        f"- set_name: `{result['set_name']}`",
        f"- training_host: `{result['training_host']}`",
        f"- training_device: `{result['training_device']}`",
        f"- gpu_name: `{result['gpu_name']}`",
        f"- policy_type: `{result['policy_type']}`",
        f"- status: `{result['status']}`",
        f"- completed_steps: `{result['completed_steps']}`",
        f"- batch_size: `{result['batch_size']}`",
        f"- effective_batch_size: `{result['effective_batch_size']}`",
        f"- dataset_num_frames: `{result['dataset_num_frames']}`",
        f"- dataset_num_episodes: `{result['dataset_num_episodes']}`",
        f"- num_learnable_params: `{result['num_learnable_params']}`",
        f"- checkpoint_100_path: `{result['checkpoint_100_path']}`",
        f"- checkpoint_200_path: `{result['checkpoint_200_path']}`",
        f"- pretrained_model_path: `{result['pretrained_model_path']}`",
        f"- model_path: `{result['model_path']}`",
        f"- train_config_path: `{result['train_config_path']}`",
        f"- mac_checkpoint_returned: `{result['mac_checkpoint_returned']}`",
        f"- mac_policy_load_status: `{result['mac_policy_load_status']}`",
        f"- mac_dummy_inference_status: `{result['mac_dummy_inference_status']}`",
        f"- dummy_action_shape: `{json.dumps(result['dummy_action_shape'])}`",
        "",
        "## 概要",
        "cicero で学習した 200 step checkpoint を Mac に回収し、`ACTPolicy.from_pretrained` と dummy inference まで通ったことを残すための記録です。",
        "これは性能主張ではなく、学習・checkpoint 生成・checkpoint 回収・Mac load・最小推論の再現性証跡です。",
        "",
        "## Known Warnings",
    ]
    for item in result["known_warnings"]:
        lines.append(f"- {item}")
    lines.extend(
        [
            "",
            "## Next Steps",
        ]
    )
    for item in result["next_steps"]:
        lines.append(f"- {item}")
    return "\n".join(lines) + "\n"


def _build_readme(result: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# ACT 200 step validation",
            "",
            f"- result_json: `results/so101_lab/act_train/{result['result_name']}.json`",
            f"- result_md: `results/so101_lab/act_train/{result['result_name']}.md`",
            f"- checkpoint_200_path: `{result['checkpoint_200_path']}`",
            f"- Mac policy load: `{result['mac_policy_load_status']}`",
            f"- Mac dummy inference: `{result['mac_dummy_inference_status']}`",
            f"- mac_policy_load_status: `{result['mac_policy_load_status']}`",
            f"- mac_dummy_inference_status: `{result['mac_dummy_inference_status']}`",
            "",
            "この README は、cicero の ACT 200 step 学習 checkpoint を Mac へ回収したあとに、その checkpoint を `ACTPolicy.from_pretrained` で読み、dummy inference まで成功したことを示すためのものです。",
            "性能評価の結果ではなく、pipeline と checkpoint 取り回しの確認記録として使ってください。",
            "",
        ]
    )
