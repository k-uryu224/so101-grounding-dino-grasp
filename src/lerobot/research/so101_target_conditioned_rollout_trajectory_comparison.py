from __future__ import annotations

import argparse
import json
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from lerobot.datasets.lerobot_dataset import LeRobotDataset

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "so101_lab" / "target_condition" / "phase20_rollout_trajectory_comparison"


@dataclass
class RunTrajectorySummary:
    run_id: str
    target_name: str
    target_condition: list[float] | None
    dataset_repo_id: str
    dataset_root: str
    num_frames: int
    action_shape: list[int]
    state_shape: list[int]
    action_mean: float
    action_std: float
    action_abs_mean: float
    action_max_abs: float
    state_start: list[float]
    state_end: list[float]
    state_delta: list[float]
    state_delta_l2: float
    rollout_executed: bool
    blocking_issues: list[str]


def compare_so101_target_conditioned_rollout_trajectories(
    *,
    run_dirs: list[str | Path],
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> tuple[dict[str, Any], Path, Path]:
    resolved_run_dirs = [Path(run_dir) for run_dir in run_dirs]
    if len(resolved_run_dirs) < 2:
        raise ValueError("at least two run directories are required")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    run_summaries: list[RunTrajectorySummary] = []
    all_issues: list[str] = []
    for run_dir in resolved_run_dirs:
        run_summary = _summarize_single_run(run_dir)
        run_summaries.append(run_summary)
        all_issues.extend(run_summary.blocking_issues)

    pair_summary = _compare_run_pair(run_summaries[0], run_summaries[1])
    comparison_summary = {
        "phase": "phase20_rollout_trajectory_comparison",
        "num_runs": len(run_summaries),
        "targets": [summary.target_name for summary in run_summaries],
        "trajectory_divergence_detected": pair_summary["trajectory_divergence_detected"],
        "mean_action_l2_diff": pair_summary["mean_action_l2_diff"],
        "mean_action_abs_diff": pair_summary["mean_action_abs_diff"],
        "max_action_abs_diff": pair_summary["max_action_abs_diff"],
        "mean_state_l2_diff": pair_summary["mean_state_l2_diff"],
        "mean_state_abs_diff": pair_summary["mean_state_abs_diff"],
        "final_state_l2_diff": pair_summary["final_state_l2_diff"],
        "robot_used": False,
        "rollout_executed_now": False,
        "training_run": False,
        "hub_push": False,
        "source_runs_robot_used": any(summary.rollout_executed for summary in run_summaries),
        "common_num_frames": pair_summary["common_num_frames"],
        "runs": [summary.__dict__ for summary in run_summaries],
        "blocking_issues": all_issues,
        "check_passed": not all_issues,
    }

    json_path = output_dir / "trajectory_comparison_summary.json"
    md_path = output_dir / "trajectory_comparison_summary.md"
    json_path.write_text(json.dumps(comparison_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(_build_markdown(comparison_summary), encoding="utf-8")
    return comparison_summary, json_path, md_path


def run_compare_so101_target_conditioned_rollout_trajectories(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare SO101 target-conditioned rollout trajectories.")
    parser.add_argument("--run_dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args(argv)

    summary, json_path, md_path = compare_so101_target_conditioned_rollout_trajectories(
        run_dirs=args.run_dirs,
        output_dir=args.output_dir,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json_path)
    print(md_path)
    return 0 if summary["check_passed"] else 1


def _summarize_single_run(run_dir: Path) -> RunTrajectorySummary:
    metadata_path = run_dir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"metadata.json not found: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    command_argv = _extract_command_argv(metadata)
    dataset_root = _extract_dataset_root(command_argv, metadata)
    dataset_repo_id = _extract_dataset_repo_id(command_argv, metadata)
    target_name = str(metadata.get("target_name", "")).strip()
    target_condition = _coerce_float_list(metadata.get("policy_input_target_condition") or metadata.get("target_condition"))

    if not dataset_root.exists():
        raise FileNotFoundError(f"dataset root not found: {dataset_root}")

    dataset = LeRobotDataset(dataset_repo_id, root=dataset_root)
    run_info = _summarize_dataset(dataset)
    return RunTrajectorySummary(
        run_id=str(metadata.get("run_id", run_dir.name)),
        target_name=target_name,
        target_condition=target_condition,
        dataset_repo_id=dataset_repo_id,
        dataset_root=str(dataset_root),
        num_frames=run_info["num_frames"],
        action_shape=run_info["action_shape"],
        state_shape=run_info["state_shape"],
        action_mean=run_info["action_mean"],
        action_std=run_info["action_std"],
        action_abs_mean=run_info["action_abs_mean"],
        action_max_abs=run_info["action_max_abs"],
        state_start=run_info["state_start"],
        state_end=run_info["state_end"],
        state_delta=run_info["state_delta"],
        state_delta_l2=run_info["state_delta_l2"],
        rollout_executed=bool(metadata.get("rollout_executed")),
        blocking_issues=[],
    )


def _summarize_dataset(dataset: LeRobotDataset) -> dict[str, Any]:
    length = len(dataset)
    if length <= 0:
        raise ValueError("dataset has no frames")

    frames: list[dict[str, Any]] = []
    for index in range(length):
        sample = dataset[index]
        if not isinstance(sample, dict):
            continue
        frames.append(sample)
    if not frames:
        raise ValueError("dataset frames could not be read")

    actions = [_to_tensor(frame.get("action")) for frame in frames]
    states = [_to_tensor(frame.get("observation.state")) for frame in frames]
    if any(action is None for action in actions):
        raise ValueError("action data could not be read")
    if any(state is None for state in states):
        raise ValueError("observation.state data could not be read")

    action_tensors = [action.flatten() for action in actions if action is not None]
    state_tensors = [state.flatten() for state in states if state is not None]
    action_stack = torch.stack(action_tensors)
    state_stack = torch.stack(state_tensors)

    state_start = state_stack[0]
    state_end = state_stack[-1]
    state_delta = state_end - state_start

    return {
        "num_frames": length,
        "action_shape": list(action_tensors[0].shape),
        "state_shape": list(state_tensors[0].shape),
        "action_mean": float(action_stack.mean().item()),
        "action_std": float(action_stack.std(unbiased=False).item()),
        "action_abs_mean": float(action_stack.abs().mean().item()),
        "action_max_abs": float(action_stack.abs().max().item()),
        "state_start": _tensor_to_list(state_start),
        "state_end": _tensor_to_list(state_end),
        "state_delta": _tensor_to_list(state_delta),
        "state_delta_l2": float(torch.linalg.vector_norm(state_delta).item()),
        "action_stack": action_stack,
        "state_stack": state_stack,
    }


def _compare_run_pair(first: RunTrajectorySummary, second: RunTrajectorySummary) -> dict[str, Any]:
    first_dataset = _load_dataset(first.dataset_repo_id, first.dataset_root)
    second_dataset = _load_dataset(second.dataset_repo_id, second.dataset_root)
    common_num_frames = min(len(first_dataset), len(second_dataset))
    if common_num_frames <= 0:
        raise ValueError("no common frames available for comparison")

    action_l2_diffs: list[float] = []
    action_abs_diffs: list[float] = []
    state_l2_diffs: list[float] = []
    state_abs_diffs: list[float] = []
    max_action_abs_diff = 0.0
    for index in range(common_num_frames):
        first_sample = first_dataset[index]
        second_sample = second_dataset[index]
        first_action = _require_tensor(first_sample.get("action"), "action")
        second_action = _require_tensor(second_sample.get("action"), "action")
        first_state = _require_tensor(first_sample.get("observation.state"), "observation.state")
        second_state = _require_tensor(second_sample.get("observation.state"), "observation.state")

        action_diff = (first_action.flatten() - second_action.flatten()).abs()
        state_diff = (first_state.flatten() - second_state.flatten()).abs()
        action_l2_diffs.append(float(torch.linalg.vector_norm(action_diff).item()))
        action_abs_diffs.append(float(action_diff.mean().item()))
        state_l2_diffs.append(float(torch.linalg.vector_norm(state_diff).item()))
        state_abs_diffs.append(float(state_diff.mean().item()))
        max_action_abs_diff = max(max_action_abs_diff, float(action_diff.max().item()))

    final_first_state = _require_tensor(first_dataset[common_num_frames - 1].get("observation.state"), "observation.state").flatten()
    final_second_state = _require_tensor(second_dataset[common_num_frames - 1].get("observation.state"), "observation.state").flatten()
    final_state_l2_diff = float(torch.linalg.vector_norm(final_first_state - final_second_state).item())
    mean_action_l2_diff = sum(action_l2_diffs) / len(action_l2_diffs)
    mean_action_abs_diff = sum(action_abs_diffs) / len(action_abs_diffs)
    mean_state_l2_diff = sum(state_l2_diffs) / len(state_l2_diffs)
    mean_state_abs_diff = sum(state_abs_diffs) / len(state_abs_diffs)
    trajectory_divergence_detected = mean_action_l2_diff > 1e-6 or final_state_l2_diff > 1e-6
    return {
        "common_num_frames": common_num_frames,
        "mean_action_l2_diff": mean_action_l2_diff,
        "mean_action_abs_diff": mean_action_abs_diff,
        "max_action_abs_diff": max_action_abs_diff,
        "mean_state_l2_diff": mean_state_l2_diff,
        "mean_state_abs_diff": mean_state_abs_diff,
        "final_state_l2_diff": final_state_l2_diff,
        "trajectory_divergence_detected": trajectory_divergence_detected,
    }


def _load_dataset(dataset_repo_id: str, dataset_root: str) -> LeRobotDataset:
    dataset_root_path = Path(dataset_root)
    return LeRobotDataset(dataset_repo_id, root=dataset_root_path)


def _extract_command_argv(metadata: dict[str, Any]) -> list[str]:
    command_argv = metadata.get("rollout_command_argv")
    if isinstance(command_argv, list):
        return [str(arg) for arg in command_argv]
    candidate = metadata.get("rollout_command_candidate")
    if isinstance(candidate, str) and candidate.strip():
        return shlex.split(candidate)
    return []


def _extract_dataset_root(command_argv: list[str], metadata: dict[str, Any]) -> Path:
    for arg in command_argv:
        if arg.startswith("--dataset.root="):
            return Path(arg.split("=", 1)[1])
    fallback = metadata.get("dataset_root")
    if isinstance(fallback, str) and fallback.strip():
        return Path(fallback.strip())
    raise FileNotFoundError("dataset.root not found in rollout metadata")


def _extract_dataset_repo_id(command_argv: list[str], metadata: dict[str, Any]) -> str:
    for arg in command_argv:
        if arg.startswith("--dataset.repo_id="):
            return arg.split("=", 1)[1].strip()
    fallback = metadata.get("dataset_repo_id")
    if isinstance(fallback, str) and fallback.strip():
        return fallback.strip()
    return ""


def _coerce_float_list(value: Any) -> list[float] | None:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        try:
            return [float(item) for item in value]
        except (TypeError, ValueError):
            return None
    return None


def _to_tensor(value: Any) -> torch.Tensor | None:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.to(dtype=torch.float32)
    try:
        return torch.as_tensor(value, dtype=torch.float32)
    except Exception:  # noqa: BLE001
        return None


def _require_tensor(value: Any, name: str) -> torch.Tensor:
    tensor = _to_tensor(value)
    if tensor is None:
        raise ValueError(f"{name} could not be read")
    return tensor


def _tensor_to_list(tensor: torch.Tensor) -> list[float]:
    return [float(item) for item in tensor.detach().cpu().flatten().tolist()]


def _build_markdown(summary: dict[str, Any]) -> str:
    run_lines = []
    for run in summary["runs"]:
        run_lines.extend(
            [
                f"- `{run['run_id']}` / `{run['target_name']}` / frames `{run['num_frames']}` / action_mean `{run['action_mean']}` / action_std `{run['action_std']}` / state_delta_l2 `{run['state_delta_l2']}`",
            ]
        )
    lines = [
        "# SO101 target-conditioned rollout trajectory comparison",
        "",
        f"- phase: `{summary['phase']}`",
        f"- num_runs: `{summary['num_runs']}`",
        f"- targets: `{summary['targets']}`",
        f"- trajectory_divergence_detected: `{summary['trajectory_divergence_detected']}`",
        f"- mean_action_l2_diff: `{summary['mean_action_l2_diff']}`",
        f"- mean_action_abs_diff: `{summary['mean_action_abs_diff']}`",
        f"- max_action_abs_diff: `{summary['max_action_abs_diff']}`",
        f"- mean_state_l2_diff: `{summary['mean_state_l2_diff']}`",
        f"- mean_state_abs_diff: `{summary['mean_state_abs_diff']}`",
        f"- final_state_l2_diff: `{summary['final_state_l2_diff']}`",
        f"- robot_used: `{summary['robot_used']}`",
        f"- rollout_executed_now: `{summary['rollout_executed_now']}`",
        f"- training_run: `{summary['training_run']}`",
        f"- hub_push: `{summary['hub_push']}`",
        f"- source_runs_robot_used: `{summary['source_runs_robot_used']}`",
        f"- common_num_frames: `{summary['common_num_frames']}`",
        "",
        "## Runs",
        "",
    ]
    lines.extend(run_lines)
    lines.extend(["", "## Blocking Issues", ""])
    if summary["blocking_issues"]:
        lines.extend(f"- {issue}" for issue in summary["blocking_issues"])
    else:
        lines.append("- none")
    return "\n".join(lines) + "\n"
