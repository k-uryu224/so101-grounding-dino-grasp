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
DEFAULT_DIRECTION_LABELS = REPO_ROOT / "configs" / "so101_lab" / "target_condition" / "phase24_same_scene_direction_labels.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "so101_lab" / "target_condition" / "phase24_target_direction_proxy_check"


@dataclass
class DirectionProxyRunSummary:
    run_id: str
    target_name: str
    target_condition: list[float] | None
    target_position_label: str
    initial_motion_proxy_dimension: str
    initial_motion_proxy_delta: float
    initial_motion_proxy_label: str
    initial_motion_expected_label: str
    direction_proxy_match: bool
    direction_proxy_unclear: bool
    dataset_repo_id: str
    dataset_root: str
    scene_image_path: str


def check_so101_target_direction_proxy(
    *,
    run_dirs: list[str | Path],
    direction_labels: str | Path = DEFAULT_DIRECTION_LABELS,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> tuple[dict[str, Any], Path, Path]:
    resolved_run_dirs = [Path(run_dir) for run_dir in run_dirs]
    if len(resolved_run_dirs) < 2:
        raise ValueError("at least two run directories are required")

    direction_labels_path = Path(direction_labels)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    issues: list[str] = []
    config = _load_direction_labels_config(direction_labels_path, issues)

    run_summaries: list[DirectionProxyRunSummary] = []
    for run_dir in resolved_run_dirs:
        try:
            run_summaries.append(_summarize_single_run(run_dir, config))
        except Exception as exc:  # noqa: BLE001
            issues.append(f"{run_dir.name}: {exc}")

    clear_runs = [run for run in run_summaries if not run.direction_proxy_unclear and run.initial_motion_expected_label != "unclear"]
    match_count = sum(
        1
        for run in clear_runs
        if run.initial_motion_proxy_label == run.initial_motion_expected_label
    )
    num_clear_labels = len(clear_runs)
    direction_proxy_match_rate = match_count / num_clear_labels if num_clear_labels else 0.0
    all_clear_runs_match = bool(num_clear_labels and match_count == num_clear_labels)

    summary = {
        "phase": "phase24_target_direction_proxy_check",
        "source_phase": "phase22_same_scene_ab",
        "direction_labels_path": str(direction_labels_path),
        "initial_motion_proxy_dimension": config["initial_motion_proxy_dimension"],
        "initial_motion_window_frames": config["initial_motion_window_frames"],
        "positive_shoulder_pan_label": config["positive_shoulder_pan_label"],
        "negative_shoulder_pan_label": config["negative_shoulder_pan_label"],
        "unclear_label": config["unclear_label"],
        "num_runs": len(run_summaries),
        "num_clear_labels": num_clear_labels,
        "num_direction_proxy_matches": match_count,
        "direction_proxy_match_rate": direction_proxy_match_rate,
        "all_clear_runs_match": all_clear_runs_match,
        "direction_proxy_evaluable": bool(num_clear_labels),
        "runs": [run.__dict__ for run in run_summaries],
        "robot_used": False,
        "rollout_executed_now": False,
        "training_run": False,
        "hub_push": False,
        "checkpoint_modified": False,
        "source_runs_robot_used": True,
        "blocking_issues": issues,
        "check_passed": not issues and bool(run_summaries),
    }

    json_path = output_dir / "target_direction_proxy_summary.json"
    md_path = output_dir / "target_direction_proxy_summary.md"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(_build_markdown(summary), encoding="utf-8")
    return summary, json_path, md_path


def run_check_so101_target_direction_proxy(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check SO101 target direction proxy.")
    parser.add_argument("--run_dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--direction_labels", type=Path, default=DEFAULT_DIRECTION_LABELS)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)

    summary, json_path, md_path = check_so101_target_direction_proxy(
        run_dirs=args.run_dirs,
        direction_labels=args.direction_labels,
        output_dir=args.output_dir,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json_path)
    print(md_path)
    return 0 if summary["check_passed"] else 1


def _load_direction_labels_config(direction_labels_path: Path, issues: list[str]) -> dict[str, Any]:
    if not direction_labels_path.exists():
        raise FileNotFoundError(f"direction labels config is missing: {direction_labels_path}")
    try:
        payload = json.loads(direction_labels_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"direction labels config is invalid JSON: {direction_labels_path}") from exc
    if not isinstance(payload, dict):
        raise ValueError("direction labels config must be a JSON object")

    initial_motion_proxy_dimension = str(payload.get("initial_motion_proxy_dimension", "shoulder_pan")).strip() or "shoulder_pan"
    initial_motion_window_frames = int(payload.get("initial_motion_window_frames", 5))
    positive_shoulder_pan_label = str(payload.get("positive_shoulder_pan_label", "right")).strip() or "right"
    negative_shoulder_pan_label = str(payload.get("negative_shoulder_pan_label", "left")).strip() or "left"
    unclear_label = str(payload.get("unclear_label", "unclear")).strip() or "unclear"
    run_entries = payload.get("runs")
    if not isinstance(run_entries, list) or not run_entries:
        issues.append("direction labels config does not contain any run entries")
        run_entries = []
    return {
        "raw": payload,
        "initial_motion_proxy_dimension": initial_motion_proxy_dimension,
        "initial_motion_window_frames": max(1, initial_motion_window_frames),
        "positive_shoulder_pan_label": positive_shoulder_pan_label,
        "negative_shoulder_pan_label": negative_shoulder_pan_label,
        "unclear_label": unclear_label,
        "runs_by_id": {str(entry.get("run_id")): entry for entry in run_entries if isinstance(entry, dict) and str(entry.get("run_id", "")).strip()},
        "runs_by_target_name": {str(entry.get("target_name")): entry for entry in run_entries if isinstance(entry, dict) and str(entry.get("target_name", "")).strip()},
    }


def _summarize_single_run(run_dir: Path, config: dict[str, Any]) -> DirectionProxyRunSummary:
    metadata_path = run_dir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"metadata.json not found: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    command_argv = _extract_command_argv(metadata)
    dataset_root = _extract_dataset_root(command_argv, metadata)
    dataset_repo_id = _extract_dataset_repo_id(command_argv, metadata, dataset_root)
    if not dataset_root.exists():
        raise FileNotFoundError(f"dataset root not found: {dataset_root}")

    run_id = str(metadata.get("run_id", run_dir.name)).strip() or run_dir.name
    target_name = str(metadata.get("target_name", "")).strip()
    target_condition = _coerce_float_list(metadata.get("policy_input_target_condition") or metadata.get("target_condition"))
    scene_image_path = str(metadata.get("scene_image_path", "")).strip()

    dataset = LeRobotDataset(dataset_repo_id, root=dataset_root)
    frames = _load_frames(dataset)
    state_stack = _stack_state(frames)
    proxy_dimension = config["initial_motion_proxy_dimension"]
    proxy_index = _resolve_dimension_index(dataset_root, proxy_dimension, state_stack.shape[1])
    window_frames = min(config["initial_motion_window_frames"], len(frames) - 1 if len(frames) > 1 else 0)
    if window_frames <= 0:
        window_frames = 1 if len(frames) > 1 else 0
    end_index = min(window_frames, len(frames) - 1)

    proxy_delta_value = float((state_stack[end_index] - state_stack[0])[proxy_index].item()) if len(frames) > 1 else 0.0
    proxy_label = _label_from_delta(
        proxy_delta_value,
        positive_label=config["positive_shoulder_pan_label"],
        negative_label=config["negative_shoulder_pan_label"],
        unclear_label=config["unclear_label"],
    )

    expected_entry = _select_direction_label_entry(config, run_id=run_id, target_name=target_name)
    if expected_entry is None:
        expected_label = config["unclear_label"]
    else:
        expected_label = str(expected_entry.get("target_position_label", config["unclear_label"])).strip() or config["unclear_label"]

    direction_proxy_unclear = proxy_label == config["unclear_label"] or expected_label == config["unclear_label"]
    direction_proxy_match = bool(not direction_proxy_unclear and proxy_label == expected_label)

    return DirectionProxyRunSummary(
        run_id=run_id,
        target_name=target_name,
        target_condition=target_condition,
        target_position_label=expected_label,
        initial_motion_proxy_dimension=proxy_dimension,
        initial_motion_proxy_delta=proxy_delta_value,
        initial_motion_proxy_label=proxy_label,
        initial_motion_expected_label=expected_label,
        direction_proxy_match=direction_proxy_match,
        direction_proxy_unclear=direction_proxy_unclear,
        dataset_repo_id=dataset_repo_id,
        dataset_root=str(dataset_root),
        scene_image_path=scene_image_path,
    )


def _select_direction_label_entry(config: dict[str, Any], *, run_id: str, target_name: str) -> dict[str, Any] | None:
    runs_by_id = config["runs_by_id"]
    runs_by_target_name = config["runs_by_target_name"]
    if run_id in runs_by_id:
        return runs_by_id[run_id]
    if target_name in runs_by_target_name:
        return runs_by_target_name[target_name]
    return None


def _load_frames(dataset: LeRobotDataset) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    for index in range(len(dataset)):
        sample = dataset[index]
        if isinstance(sample, dict):
            frames.append(sample)
    if not frames:
        raise ValueError("dataset frames could not be read")
    return frames


def _stack_state(frames: list[dict[str, Any]]) -> torch.Tensor:
    states = [_require_tensor(frame.get("observation.state"), "observation.state").flatten() for frame in frames]
    return torch.stack(states)


def _resolve_dimension_index(dataset_root: Path, dim_name: str, width: int) -> int:
    info_path = dataset_root / "meta" / "info.json"
    if info_path.exists():
        try:
            payload = json.loads(info_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            payload = {}
        if isinstance(payload, dict):
            state_names = payload.get("state_names") or payload.get("observation.state") or []
            if isinstance(state_names, list):
                normalized = [str(item) for item in state_names]
                if dim_name in normalized:
                    return normalized.index(dim_name)
    default_order = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    if dim_name in default_order:
        return min(default_order.index(dim_name), width - 1)
    return 0 if width > 0 else 0


def _label_from_delta(delta: float, *, positive_label: str, negative_label: str, unclear_label: str) -> str:
    if abs(delta) <= 1e-6:
        return unclear_label
    return positive_label if delta > 0 else negative_label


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


def _extract_dataset_repo_id(command_argv: list[str], metadata: dict[str, Any], dataset_root: Path) -> str:
    for arg in command_argv:
        if arg.startswith("--dataset.repo_id="):
            return arg.split("=", 1)[1].strip()
    for key in ("dataset_repo_id", "rollout_dataset_repo_id", "repo_id"):
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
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


def _build_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# SO101 target direction proxy check",
        "",
        f"- phase: `{summary['phase']}`",
        f"- source_phase: `{summary['source_phase']}`",
        f"- direction_labels_path: `{summary['direction_labels_path']}`",
        f"- initial_motion_proxy_dimension: `{summary['initial_motion_proxy_dimension']}`",
        f"- initial_motion_window_frames: `{summary['initial_motion_window_frames']}`",
        f"- positive_shoulder_pan_label: `{summary['positive_shoulder_pan_label']}`",
        f"- negative_shoulder_pan_label: `{summary['negative_shoulder_pan_label']}`",
        f"- unclear_label: `{summary['unclear_label']}`",
        f"- num_runs: `{summary['num_runs']}`",
        f"- num_clear_labels: `{summary['num_clear_labels']}`",
        f"- num_direction_proxy_matches: `{summary['num_direction_proxy_matches']}`",
        f"- direction_proxy_match_rate: `{summary['direction_proxy_match_rate']}`",
        f"- all_clear_runs_match: `{summary['all_clear_runs_match']}`",
        f"- direction_proxy_evaluable: `{summary['direction_proxy_evaluable']}`",
        f"- robot_used: `{summary['robot_used']}`",
        f"- rollout_executed_now: `{summary['rollout_executed_now']}`",
        f"- training_run: `{summary['training_run']}`",
        f"- hub_push: `{summary['hub_push']}`",
        f"- checkpoint_modified: `{summary['checkpoint_modified']}`",
        "",
        "## Run Details",
        "",
        "| run_id | target_name | expected | proxy | delta | match | unclear |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for run in summary["runs"]:
        lines.append(
            "| `{run_id}` | `{target_name}` | `{expected}` | `{proxy}` | `{delta}` | `{match}` | `{unclear}` |".format(
                run_id=run["run_id"],
                target_name=run["target_name"],
                expected=run["initial_motion_expected_label"],
                proxy=run["initial_motion_proxy_label"],
                delta=run["initial_motion_proxy_delta"],
                match=run["direction_proxy_match"],
                unclear=run["direction_proxy_unclear"],
            )
        )
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("- 手動の target position label と初期 motion proxy の粗い整合を確認するための解析です。")
    lines.append("- これは成功した grasp の証明ではなく、target_condition による初期方向の傾向を見るための補助指標です。")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(run_check_so101_target_direction_proxy())
