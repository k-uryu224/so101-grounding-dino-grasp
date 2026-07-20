from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.research.so101_target_condition import TARGET_NAMES, target_name_to_one_hot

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
DEFAULT_DATASET_ROOT = REPO_ROOT / "results" / "lerobot_datasets" / "so101-object-target-grasp-v1-10demo-target-conditioned"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "so101_lab" / "target_condition"


@dataclass
class DivergenceSample:
    sample_index: int
    episode_index: int
    action_pen: list[float]
    action_white_box: list[float]
    action_diff: list[float]
    l2_diff: float
    mean_abs_diff: float
    max_abs_diff: float


def check_so101_target_condition_action_divergence(
    *,
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT,
    dataset_root: str | Path = DEFAULT_DATASET_ROOT,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    num_samples: int = 10,
) -> tuple[dict[str, Any], Path, Path]:
    checkpoint_path = Path(checkpoint_path)
    dataset_root = Path(dataset_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    issues: list[str] = []
    policy_loaded = False
    policy_class = ""
    device = _choose_device()

    if not checkpoint_path.exists():
        issues.append(f"checkpoint path is missing: {checkpoint_path}")
    if not dataset_root.exists():
        issues.append(f"dataset root is missing: {dataset_root}")

    policy = None
    if checkpoint_path.exists():
        try:
            policy = ACTPolicy.from_pretrained(str(checkpoint_path))
            policy = policy.to(device)
            policy.eval()
            policy_loaded = True
            policy_class = policy.__class__.__name__
        except Exception as exc:  # noqa: BLE001
            issues.append(f"policy load failed: {exc}")

    dataset_repo_id = _resolve_dataset_repo_id(dataset_root)
    dataset = None
    if dataset_root.exists():
        try:
            dataset = LeRobotDataset(repo_id=dataset_repo_id, root=dataset_root)
        except Exception as exc:  # noqa: BLE001
            issues.append(f"dataset load failed: {exc}")

    sample_results: list[DivergenceSample] = []
    if policy_loaded and policy is not None and dataset is not None:
        observations = _select_representative_observations(dataset, limit=num_samples)
        for sample_index, observation in enumerate(observations):
            try:
                action_pen = _select_action_for_target(policy, observation, "pen", device=device)
                action_white_box = _select_action_for_target(policy, observation, "white_box", device=device)
                action_diff = (action_pen - action_white_box).abs()
                l2_diff = float(torch.linalg.vector_norm(action_diff).item())
                mean_abs_diff = float(action_diff.mean().item())
                max_abs_diff = float(action_diff.max().item())
                episode_index = int(observation.get("episode_index", sample_index))
                sample_results.append(
                    DivergenceSample(
                        sample_index=sample_index,
                        episode_index=episode_index,
                        action_pen=_tensor_to_list(action_pen),
                        action_white_box=_tensor_to_list(action_white_box),
                        action_diff=_tensor_to_list(action_diff),
                        l2_diff=l2_diff,
                        mean_abs_diff=mean_abs_diff,
                        max_abs_diff=max_abs_diff,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                issues.append(f"sample {sample_index} divergence check failed: {exc}")

    l2_diffs = [sample.l2_diff for sample in sample_results]
    mean_abs_diffs = [sample.mean_abs_diff for sample in sample_results]
    max_abs_diffs = [sample.max_abs_diff for sample in sample_results]
    nonzero_diff_count = sum(1 for value in l2_diffs if value > 1e-6)
    mean_l2_diff = sum(l2_diffs) / len(l2_diffs) if l2_diffs else 0.0
    mean_abs_diff = sum(mean_abs_diffs) / len(mean_abs_diffs) if mean_abs_diffs else 0.0
    max_abs_diff = max(max_abs_diffs) if max_abs_diffs else 0.0
    divergence_detected = mean_l2_diff > 1e-6

    summary = {
        "checkpoint_path": str(checkpoint_path),
        "dataset_root": str(dataset_root),
        "num_samples": len(sample_results),
        "target_names": list(TARGET_NAMES),
        "mean_l2_diff": mean_l2_diff,
        "mean_abs_diff": mean_abs_diff,
        "max_abs_diff": max_abs_diff,
        "nonzero_diff_count": nonzero_diff_count,
        "divergence_detected": divergence_detected,
        "robot_used": False,
        "rollout_executed": False,
        "training_run": False,
        "hub_push": False,
        "policy_loaded": policy_loaded,
        "policy_class": policy_class,
        "blocking_issues": issues,
        "samples": [sample.__dict__ for sample in sample_results],
        "check_passed": not issues and policy_loaded and bool(sample_results),
    }

    json_path = output_dir / "target_condition_action_divergence_check.json"
    md_path = output_dir / "target_condition_action_divergence_check.md"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(_build_markdown(summary), encoding="utf-8")
    return summary, json_path, md_path


def run_check_so101_target_condition_action_divergence(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check SO101 target_condition action divergence.")
    parser.add_argument("--checkpoint_path", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--dataset_root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--num_samples", type=int, default=10)
    args = parser.parse_args(argv)

    summary, json_path, md_path = check_so101_target_condition_action_divergence(
        checkpoint_path=args.checkpoint_path,
        dataset_root=args.dataset_root,
        output_dir=args.output_dir,
        num_samples=args.num_samples,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json_path)
    print(md_path)
    return 0 if summary["check_passed"] else 1


def _resolve_dataset_repo_id(dataset_root: Path) -> str:
    info_path = dataset_root / "meta" / "info.json"
    if info_path.exists():
        try:
            payload = json.loads(info_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            payload = {}
        if isinstance(payload, dict):
            repo_id = payload.get("repo_id")
            if isinstance(repo_id, str) and repo_id.strip():
                return repo_id.strip()
    return dataset_root.name


def _select_representative_observations(dataset: LeRobotDataset, *, limit: int) -> list[dict[str, Any]]:
    observations: list[dict[str, Any]] = []
    seen_episodes: set[int] = set()
    max_items = len(dataset)
    for index in range(max_items):
        sample = dataset[index]
        if not isinstance(sample, dict):
            continue
        episode_index = sample.get("episode_index")
        episode_index_int = int(episode_index) if isinstance(episode_index, (int, float)) else index
        if episode_index_int in seen_episodes:
            continue
        seen_episodes.add(episode_index_int)
        observations.append(sample)
        if len(observations) >= limit:
            break
    return observations


def _select_action_for_target(
    policy: ACTPolicy,
    observation: dict[str, Any],
    target_name: str,
    *,
    device: torch.device,
) -> torch.Tensor:
    batch = {
        "observation.state": _to_batch_tensor(observation.get("observation.state"), device=device),
        "observation.environment_state": _to_batch_tensor(observation.get("observation.environment_state"), device=device),
        "observation.target_condition": torch.tensor([target_name_to_one_hot(target_name)], dtype=torch.float32, device=device),
    }
    action = policy.select_action(batch)
    if action.ndim > 1 and action.shape[0] == 1:
        return action.squeeze(0)
    return action


def _to_batch_tensor(value: Any, *, device: torch.device) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        tensor = value.to(device=device, dtype=torch.float32)
    else:
        tensor = torch.as_tensor(value, dtype=torch.float32, device=device)
    if tensor.ndim == 0:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
    return tensor


def _tensor_to_list(tensor: torch.Tensor) -> list[float]:
    return [float(value) for value in tensor.detach().cpu().flatten().tolist()]


def _choose_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _build_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# SO101 target_condition action divergence check",
        "",
        f"- checkpoint_path: `{summary['checkpoint_path']}`",
        f"- dataset_root: `{summary['dataset_root']}`",
        f"- num_samples: `{summary['num_samples']}`",
        f"- target_names: `{summary['target_names']}`",
        f"- mean_l2_diff: `{summary['mean_l2_diff']}`",
        f"- mean_abs_diff: `{summary['mean_abs_diff']}`",
        f"- max_abs_diff: `{summary['max_abs_diff']}`",
        f"- nonzero_diff_count: `{summary['nonzero_diff_count']}`",
        f"- divergence_detected: `{summary['divergence_detected']}`",
        f"- robot_used: `{summary['robot_used']}`",
        f"- rollout_executed: `{summary['rollout_executed']}`",
        f"- training_run: `{summary['training_run']}`",
        f"- hub_push: `{summary['hub_push']}`",
        f"- policy_loaded: `{summary['policy_loaded']}`",
        f"- policy_class: `{summary['policy_class']}`",
        "",
        "## Samples",
        "",
    ]
    for sample in summary["samples"]:
        lines.extend(
            [
                f"- sample `{sample['sample_index']}` / episode `{sample['episode_index']}`: l2=`{sample['l2_diff']}` mean_abs=`{sample['mean_abs_diff']}` max_abs=`{sample['max_abs_diff']}`",
            ]
        )
    lines.extend(["", "## Blocking Issues", ""])
    if summary["blocking_issues"]:
        lines.extend(f"- {issue}" for issue in summary["blocking_issues"])
    else:
        lines.append("- none")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(run_check_so101_target_condition_action_divergence())
