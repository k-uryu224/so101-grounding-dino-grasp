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
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "so101_lab" / "target_condition" / "phase21_action_dimension_analysis"
SOURCE_PHASE20_SUMMARY = (
    REPO_ROOT
    / "results"
    / "so101_lab"
    / "target_condition"
    / "phase20_rollout_trajectory_comparison"
    / "trajectory_comparison_summary.json"
)
DEFAULT_ACTION_DIM_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
DEFAULT_STATE_DIM_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


@dataclass
class RunDimensionSummary:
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
    action_dim_names: list[str]
    state_dim_names: list[str]
    rollout_executed: bool
    blocking_issues: list[str]
    action_dimensions: list[dict[str, Any]]
    state_dimensions: list[dict[str, Any]]


def analyze_so101_target_conditioned_action_dimensions(
    *,
    run_dirs: list[str | Path],
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> tuple[dict[str, Any], Path, Path]:
    resolved_run_dirs = [Path(run_dir) for run_dir in run_dirs]
    if len(resolved_run_dirs) < 2:
        raise ValueError("at least two run directories are required")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    run_summaries: list[RunDimensionSummary] = []
    all_issues: list[str] = []
    for run_dir in resolved_run_dirs:
        run_summary = _summarize_single_run(run_dir)
        run_summaries.append(run_summary)
        all_issues.extend(run_summary.blocking_issues)

    comparison_summary = _compare_run_pair(run_summaries[0], run_summaries[1])
    phase_label = _resolve_phase_label(output_dir)
    summary = {
        "phase": phase_label,
        "source_phase20_summary": str(SOURCE_PHASE20_SUMMARY),
        "trajectory_divergence_detected": comparison_summary["trajectory_divergence_detected"],
        "dominant_action_dimension": comparison_summary["dominant_action_dimension"],
        "dominant_state_dimension": comparison_summary["dominant_state_dimension"],
        "top_action_diff_dims": comparison_summary["top_action_diff_dims"],
        "top_state_delta_diff_dims": comparison_summary["top_state_delta_diff_dims"],
        "action_dimensions": comparison_summary["action_dimensions"],
        "state_dimensions": comparison_summary["state_dimensions"],
        "robot_used": False,
        "rollout_executed_now": False,
        "training_run": False,
        "hub_push": False,
        "num_runs": len(run_summaries),
        "targets": [run.target_name for run in run_summaries],
        "common_num_frames": comparison_summary["common_num_frames"],
        "mean_action_l2_diff": comparison_summary["mean_action_l2_diff"],
        "mean_action_abs_diff": comparison_summary["mean_action_abs_diff"],
        "max_action_abs_diff": comparison_summary["max_action_abs_diff"],
        "mean_state_l2_diff": comparison_summary["mean_state_l2_diff"],
        "mean_state_abs_diff": comparison_summary["mean_state_abs_diff"],
        "final_state_l2_diff": comparison_summary["final_state_l2_diff"],
        "runs": [run.__dict__ for run in run_summaries],
        "blocking_issues": all_issues,
        "check_passed": not all_issues,
    }

    json_path = output_dir / "action_dimension_analysis_summary.json"
    md_path = output_dir / "action_dimension_analysis_summary.md"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(_build_markdown(summary), encoding="utf-8")
    return summary, json_path, md_path


def run_analyze_so101_target_conditioned_action_dimensions(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze SO101 target-conditioned action dimensions.")
    parser.add_argument("--run_dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args(argv)

    summary, json_path, md_path = analyze_so101_target_conditioned_action_dimensions(
        run_dirs=args.run_dirs,
        output_dir=args.output_dir,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json_path)
    print(md_path)
    return 0 if summary["check_passed"] else 1


def _resolve_phase_label(output_dir: Path) -> str:
    output_name = output_dir.name.lower()
    if "phase23" in output_name:
        return "phase23_action_dimension_analysis"
    return "phase21_action_dimension_analysis"


def _summarize_single_run(run_dir: Path) -> RunDimensionSummary:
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
    frames = _load_frames(dataset)
    action_stack, state_stack = _stack_action_state(frames)
    action_dim_names = _load_dimension_names(dataset_root, "action", action_stack.shape[1])
    state_dim_names = _load_dimension_names(dataset_root, "state", state_stack.shape[1])
    action_dimension_rows = _build_action_dimension_rows(action_stack, action_dim_names)
    state_dimension_rows = _build_state_dimension_rows(state_stack, state_dim_names)
    state_start = state_stack[0]
    state_end = state_stack[-1]
    state_delta = state_end - state_start

    return RunDimensionSummary(
        run_id=str(metadata.get("run_id", run_dir.name)),
        target_name=target_name,
        target_condition=target_condition,
        dataset_repo_id=dataset_repo_id,
        dataset_root=str(dataset_root),
        num_frames=len(frames),
        action_shape=list(action_stack.shape[1:]),
        state_shape=list(state_stack.shape[1:]),
        action_mean=float(action_stack.mean().item()),
        action_std=float(action_stack.std(unbiased=False).item()),
        action_abs_mean=float(action_stack.abs().mean().item()),
        action_max_abs=float(action_stack.abs().max().item()),
        state_start=_tensor_to_list(state_start),
        state_end=_tensor_to_list(state_end),
        state_delta=_tensor_to_list(state_delta),
        state_delta_l2=float(torch.linalg.vector_norm(state_delta).item()),
        action_dim_names=action_dim_names,
        state_dim_names=state_dim_names,
        rollout_executed=bool(metadata.get("rollout_executed")),
        blocking_issues=[],
        action_dimensions=action_dimension_rows,
        state_dimensions=state_dimension_rows,
    )


def _load_frames(dataset: LeRobotDataset) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    for index in range(len(dataset)):
        sample = dataset[index]
        if isinstance(sample, dict):
            frames.append(sample)
    if not frames:
        raise ValueError("dataset frames could not be read")
    return frames


def _stack_action_state(frames: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor]:
    actions = [_require_tensor(frame.get("action"), "action").flatten() for frame in frames]
    states = [_require_tensor(frame.get("observation.state"), "observation.state").flatten() for frame in frames]
    action_stack = torch.stack(actions)
    state_stack = torch.stack(states)
    return action_stack, state_stack


def _build_action_dimension_rows(action_stack: torch.Tensor, dim_names: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for dim_index, dim_name in enumerate(dim_names):
        series = action_stack[:, dim_index]
        sign_values = torch.sign(series)
        rows.append(
            {
                "index": dim_index,
                "name": dim_name,
                "mean_pen": float(series.mean().item()),
                "mean_white_box": float(series.mean().item()),
                "mean_diff": 0.0,
                "mean_abs_diff": 0.0,
                "max_abs_diff": 0.0,
                "std_pen": float(series.std(unbiased=False).item()),
                "std_white_box": float(series.std(unbiased=False).item()),
                "sign_pen": _sign_summary(sign_values),
                "sign_white_box": _sign_summary(sign_values),
                "sign_changed": False,
            }
        )
    return rows


def _build_state_dimension_rows(state_stack: torch.Tensor, dim_names: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for dim_index, dim_name in enumerate(dim_names):
        series = state_stack[:, dim_index]
        start_value = float(series[0].item())
        end_value = float(series[-1].item())
        delta = end_value - start_value
        rows.append(
            {
                "index": dim_index,
                "name": dim_name,
                "start_pen": start_value,
                "end_pen": end_value,
                "delta_pen": delta,
                "start_white_box": start_value,
                "end_white_box": end_value,
                "delta_white_box": delta,
                "delta_diff": 0.0,
                "abs_delta_diff": 0.0,
            }
        )
    return rows


def _compare_run_pair(first: RunDimensionSummary, second: RunDimensionSummary) -> dict[str, Any]:
    first_dataset = _load_dataset(first.dataset_repo_id, first.dataset_root)
    second_dataset = _load_dataset(second.dataset_repo_id, second.dataset_root)
    common_num_frames = min(len(first_dataset), len(second_dataset))
    if common_num_frames <= 0:
        raise ValueError("no common frames available for comparison")

    first_actions: list[torch.Tensor] = []
    second_actions: list[torch.Tensor] = []
    first_states: list[torch.Tensor] = []
    second_states: list[torch.Tensor] = []
    for index in range(common_num_frames):
        first_sample = first_dataset[index]
        second_sample = second_dataset[index]
        first_action = _require_tensor(first_sample.get("action"), "action").flatten()
        second_action = _require_tensor(second_sample.get("action"), "action").flatten()
        first_state = _require_tensor(first_sample.get("observation.state"), "observation.state").flatten()
        second_state = _require_tensor(second_sample.get("observation.state"), "observation.state").flatten()
        first_actions.append(first_action)
        second_actions.append(second_action)
        first_states.append(first_state)
        second_states.append(second_state)

    first_action_stack = torch.stack(first_actions)
    second_action_stack = torch.stack(second_actions)
    first_state_stack = torch.stack(first_states)
    second_state_stack = torch.stack(second_states)

    action_delta_stack = first_action_stack - second_action_stack
    state_delta_stack = first_state_stack - second_state_stack
    action_abs_stack = action_delta_stack.abs()
    state_abs_stack = state_delta_stack.abs()

    action_dimensions = _build_action_comparison_rows(first_action_stack, second_action_stack, first.action_dim_names)
    state_dimensions = _build_state_comparison_rows(first_state_stack, second_state_stack, first.state_dim_names)
    action_mean_abs = action_abs_stack.mean(dim=0)
    state_mean_abs = state_abs_stack.mean(dim=0)
    action_max_abs = action_abs_stack.max(dim=0).values
    state_max_abs = state_abs_stack.max(dim=0).values

    first_state_start = first_state_stack[0]
    first_state_end = first_state_stack[common_num_frames - 1]
    second_state_start = second_state_stack[0]
    second_state_end = second_state_stack[common_num_frames - 1]
    first_state_delta = first_state_end - first_state_start
    second_state_delta = second_state_end - second_state_start
    state_delta_diff = (first_state_delta - second_state_delta).abs()

    top_action_diff_dims = _top_dimension_rows(action_mean_abs, action_max_abs, first.action_dim_names, rows=action_dimensions)
    top_state_delta_diff_dims = _top_dimension_rows(state_delta_diff, state_delta_diff, first.state_dim_names, rows=state_dimensions)

    dominant_action_dimension = top_action_diff_dims[0]["name"] if top_action_diff_dims else ""
    dominant_state_dimension = top_state_delta_diff_dims[0]["name"] if top_state_delta_diff_dims else ""
    trajectory_divergence_detected = bool(action_mean_abs.max().item() > 1e-6 or state_delta_diff.max().item() > 1e-6)
    return {
        "common_num_frames": common_num_frames,
        "mean_action_l2_diff": float(torch.linalg.vector_norm(action_delta_stack.mean(dim=0)).item()),
        "mean_action_abs_diff": float(action_mean_abs.mean().item()),
        "max_action_abs_diff": float(action_max_abs.max().item()),
        "mean_state_l2_diff": float(torch.linalg.vector_norm(state_delta_stack.mean(dim=0)).item()),
        "mean_state_abs_diff": float(state_mean_abs.mean().item()),
        "final_state_l2_diff": float(torch.linalg.vector_norm(first_state_end - second_state_end).item()),
        "trajectory_divergence_detected": trajectory_divergence_detected,
        "dominant_action_dimension": dominant_action_dimension,
        "dominant_state_dimension": dominant_state_dimension,
        "top_action_diff_dims": top_action_diff_dims,
        "top_state_delta_diff_dims": top_state_delta_diff_dims,
        "action_dimensions": action_dimensions,
        "state_dimensions": state_dimensions,
    }


def _build_action_comparison_rows(first_action_stack: torch.Tensor, second_action_stack: torch.Tensor, dim_names: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    delta_stack = first_action_stack - second_action_stack
    for dim_index, dim_name in enumerate(dim_names):
        first_series = first_action_stack[:, dim_index]
        second_series = second_action_stack[:, dim_index]
        delta_series = delta_stack[:, dim_index]
        rows.append(
            {
                "index": dim_index,
                "name": dim_name,
                "mean_pen": float(first_series.mean().item()),
                "mean_white_box": float(second_series.mean().item()),
                "mean_diff": float(delta_series.mean().item()),
                "mean_abs_diff": float(delta_series.abs().mean().item()),
                "max_abs_diff": float(delta_series.abs().max().item()),
                "std_pen": float(first_series.std(unbiased=False).item()),
                "std_white_box": float(second_series.std(unbiased=False).item()),
                "sign_pen": _sign_summary(first_series),
                "sign_white_box": _sign_summary(second_series),
                "sign_changed": _sign_summary(first_series) != _sign_summary(second_series),
            }
        )
    return rows


def _build_state_comparison_rows(first_state_stack: torch.Tensor, second_state_stack: torch.Tensor, dim_names: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    first_start = first_state_stack[0]
    first_end = first_state_stack[-1]
    second_start = second_state_stack[0]
    second_end = second_state_stack[-1]
    first_delta = first_end - first_start
    second_delta = second_end - second_start
    delta_diff = first_delta - second_delta
    for dim_index, dim_name in enumerate(dim_names):
        rows.append(
            {
                "index": dim_index,
                "name": dim_name,
                "start_pen": float(first_start[dim_index].item()),
                "end_pen": float(first_end[dim_index].item()),
                "delta_pen": float(first_delta[dim_index].item()),
                "start_white_box": float(second_start[dim_index].item()),
                "end_white_box": float(second_end[dim_index].item()),
                "delta_white_box": float(second_delta[dim_index].item()),
                "delta_diff": float(delta_diff[dim_index].item()),
                "abs_delta_diff": float(delta_diff[dim_index].abs().item()),
            }
        )
    return rows


def _top_dimension_rows(
    score: torch.Tensor,
    max_score: torch.Tensor,
    dim_names: list[str],
    *,
    rows: list[dict[str, Any]],
    top_k: int = 3,
) -> list[dict[str, Any]]:
    comparison_rows: list[dict[str, Any]] = []
    for dim_index, dim_name in enumerate(dim_names):
        row = dict(rows[dim_index])
        row["name"] = dim_name
        row["score"] = float(score[dim_index].item())
        row["max_score"] = float(max_score[dim_index].item())
        comparison_rows.append(row)
    comparison_rows.sort(key=lambda row: row["score"], reverse=True)
    return comparison_rows[:top_k]


def _load_dataset(dataset_repo_id: str, dataset_root: str) -> LeRobotDataset:
    return LeRobotDataset(dataset_repo_id, root=Path(dataset_root))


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


def _load_dimension_names(dataset_root: Path, field_name: str, width: int) -> list[str]:
    info_path = dataset_root / "meta" / "info.json"
    if info_path.exists():
        try:
            payload = json.loads(info_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            payload = {}
        if isinstance(payload, dict):
            candidates = payload.get(f"{field_name}_names") or payload.get(field_name) or []
            if isinstance(candidates, list) and len(candidates) == width and all(isinstance(item, str) for item in candidates):
                return [str(item) for item in candidates]
    if field_name == "action":
        return DEFAULT_ACTION_DIM_NAMES[:width] if width <= len(DEFAULT_ACTION_DIM_NAMES) else [f"dim_{index}" for index in range(width)]
    return DEFAULT_STATE_DIM_NAMES[:width] if width <= len(DEFAULT_STATE_DIM_NAMES) else [f"dim_{index}" for index in range(width)]


def _coerce_float_list(value: Any) -> list[float] | None:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        try:
            return [float(item) for item in value]
        except (TypeError, ValueError):
            return None
    return None


def _require_tensor(value: Any, name: str) -> torch.Tensor:
    tensor = _to_tensor(value)
    if tensor is None:
        raise ValueError(f"{name} could not be read")
    return tensor


def _to_tensor(value: Any) -> torch.Tensor | None:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.to(dtype=torch.float32)
    try:
        return torch.as_tensor(value, dtype=torch.float32)
    except Exception:  # noqa: BLE001
        return None


def _tensor_to_list(tensor: torch.Tensor) -> list[float]:
    return [float(item) for item in tensor.detach().cpu().flatten().tolist()]


def _sign_summary(sign_values: torch.Tensor) -> str:
    positive = int((sign_values > 0).sum().item())
    negative = int((sign_values < 0).sum().item())
    zero = int((sign_values == 0).sum().item())
    if positive >= negative and positive >= zero:
        return "positive"
    if negative >= positive and negative >= zero:
        return "negative"
    return "zero"


def _build_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# SO101 target-conditioned action dimension analysis",
        "",
        f"- phase: `{summary['phase']}`",
        f"- source_phase20_summary: `{summary['source_phase20_summary']}`",
        f"- trajectory_divergence_detected: `{summary['trajectory_divergence_detected']}`",
        f"- dominant_action_dimension: `{summary['dominant_action_dimension']}`",
        f"- dominant_state_dimension: `{summary['dominant_state_dimension']}`",
        f"- robot_used: `{summary['robot_used']}`",
        f"- rollout_executed_now: `{summary['rollout_executed_now']}`",
        f"- training_run: `{summary['training_run']}`",
        f"- hub_push: `{summary['hub_push']}`",
        f"- num_runs: `{summary['num_runs']}`",
        f"- targets: `{summary['targets']}`",
        f"- common_num_frames: `{summary['common_num_frames']}`",
        f"- mean_action_l2_diff: `{summary['mean_action_l2_diff']}`",
        f"- mean_action_abs_diff: `{summary['mean_action_abs_diff']}`",
        f"- max_action_abs_diff: `{summary['max_action_abs_diff']}`",
        f"- mean_state_l2_diff: `{summary['mean_state_l2_diff']}`",
        f"- mean_state_abs_diff: `{summary['mean_state_abs_diff']}`",
        f"- final_state_l2_diff: `{summary['final_state_l2_diff']}`",
        "",
        "## Top Action Diff Dims",
        "",
    ]
    for row in summary["top_action_diff_dims"]:
        lines.append(f"- `{row['name']}`: score `{row['score']}`, max `{row['max_score']}`")
    lines.extend(["", "## Top State Delta Diff Dims", ""])
    for row in summary["top_state_delta_diff_dims"]:
        lines.append(f"- `{row['name']}`: score `{row['score']}`, max `{row['max_score']}`")
    lines.extend(["", "## Runs", ""])
    for run in summary["runs"]:
        lines.append(
            f"- `{run['run_id']}` / `{run['target_name']}` / frames `{run['num_frames']}` / dominant action `{summary['dominant_action_dimension']}`"
        )
    lines.extend(["", "## Blocking Issues", ""])
    if summary["blocking_issues"]:
        lines.extend(f"- {issue}" for issue in summary["blocking_issues"])
    else:
        lines.append("- none")
    return "\n".join(lines) + "\n"
