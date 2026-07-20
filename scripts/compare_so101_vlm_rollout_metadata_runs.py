from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for candidate in (REPO_ROOT, SCRIPT_DIR):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from summarize_so101_vlm_rollout_metadata_run import build_audit_summary


def _safe_float(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _read_run_summary(run_dir: Path) -> dict[str, Any]:
    summary = build_audit_summary(run_dir)
    return summary


def build_comparison_summary(run_dirs: list[Path]) -> dict[str, Any]:
    run_summaries = [_read_run_summary(run_dir) for run_dir in run_dirs]

    targets: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "total_runs": 0,
            "success_count": 0,
            "rollout_returncode_zero_count": 0,
            "episode_saved_count": 0,
            "rollout_finished_count": 0,
            "hub_push_disabled_count": 0,
            "slow_loop_warning_count": 0,
            "rollout_timed_out_count": 0,
            "rollout_interrupted_count": 0,
            "rollout_process_terminated_count": 0,
            "metadata_write_completed_count": 0,
            "vlm_safety_gate_enabled_count": 0,
            "vlm_safety_gate_passed_count": 0,
            "vlm_safety_gate_blocked_count": 0,
            "target_visible_count": 0,
            "target_name_match_count": 0,
            "validation_valid_count": 0,
            "confidences": [],
            "run_ids": [],
        }
    )

    total_runs = len(run_summaries)
    success_count = 0
    rollout_returncode_zero_count = 0
    episode_saved_count = 0
    rollout_finished_count = 0
    hub_push_disabled_count = 0
    slow_loop_warning_count = 0
    rollout_timed_out_count = 0
    rollout_interrupted_count = 0
    rollout_process_terminated_count = 0
    metadata_write_completed_count = 0
    vlm_safety_gate_enabled_count = 0
    vlm_safety_gate_passed_count = 0
    vlm_safety_gate_blocked_count = 0
    target_visible_count = 0
    target_name_match_count = 0
    validation_valid_count = 0

    for summary in run_summaries:
        run_id = summary.get("run_id")
        target_name = summary.get("target_name")
        target_bucket = targets[str(target_name)] if target_name is not None else targets[""]
        target_bucket["total_runs"] += 1
        target_bucket["run_ids"].append(run_id)

        rollout_executed = bool(summary.get("rollout_executed"))
        rollout_returncode = summary.get("rollout_returncode")
        rollout_returncode_zero = rollout_returncode == 0
        episode_saved = bool(summary.get("episode_saved"))
        rollout_finished = bool(summary.get("rollout_finished"))
        hub_push_disabled = bool(summary.get("hub_push_disabled"))
        slow_loop_warning_detected = bool(summary.get("slow_loop_warning_detected"))
        rollout_timed_out = bool(summary.get("rollout_timed_out"))
        rollout_interrupted = bool(summary.get("rollout_interrupted"))
        rollout_process_terminated = bool(summary.get("rollout_process_terminated"))
        metadata_write_completed = bool(summary.get("metadata_write_completed"))
        vlm_safety_gate_enabled = bool(summary.get("vlm_safety_gate_enabled"))
        vlm_safety_gate_passed = bool(summary.get("vlm_safety_gate_passed"))
        target_visible = bool(summary.get("target_visible"))
        target_name_match = bool(summary.get("target_name_match"))
        validation_valid = bool(summary.get("validation_valid"))
        confidence = _safe_float(summary.get("confidence"))

        is_success = rollout_executed and rollout_returncode_zero and validation_valid
        if is_success:
            success_count += 1
        if rollout_returncode_zero:
            rollout_returncode_zero_count += 1
        if episode_saved:
            episode_saved_count += 1
        if rollout_finished:
            rollout_finished_count += 1
        if hub_push_disabled:
            hub_push_disabled_count += 1
        if slow_loop_warning_detected:
            slow_loop_warning_count += 1
        if rollout_timed_out:
            rollout_timed_out_count += 1
        if rollout_interrupted:
            rollout_interrupted_count += 1
        if rollout_process_terminated:
            rollout_process_terminated_count += 1
        if metadata_write_completed:
            metadata_write_completed_count += 1
        if vlm_safety_gate_enabled:
            vlm_safety_gate_enabled_count += 1
        if vlm_safety_gate_passed:
            vlm_safety_gate_passed_count += 1
        if vlm_safety_gate_enabled and not vlm_safety_gate_passed:
            vlm_safety_gate_blocked_count += 1
        if target_visible:
            target_visible_count += 1
        if target_name_match:
            target_name_match_count += 1
        if validation_valid:
            validation_valid_count += 1

        target_bucket["success_count"] += int(is_success)
        target_bucket["rollout_returncode_zero_count"] += int(rollout_returncode_zero)
        target_bucket["episode_saved_count"] += int(episode_saved)
        target_bucket["rollout_finished_count"] += int(rollout_finished)
        target_bucket["hub_push_disabled_count"] += int(hub_push_disabled)
        target_bucket["slow_loop_warning_count"] += int(slow_loop_warning_detected)
        target_bucket["rollout_timed_out_count"] += int(rollout_timed_out)
        target_bucket["rollout_interrupted_count"] += int(rollout_interrupted)
        target_bucket["rollout_process_terminated_count"] += int(rollout_process_terminated)
        target_bucket["metadata_write_completed_count"] += int(metadata_write_completed)
        target_bucket["vlm_safety_gate_enabled_count"] += int(vlm_safety_gate_enabled)
        target_bucket["vlm_safety_gate_passed_count"] += int(vlm_safety_gate_passed)
        target_bucket["vlm_safety_gate_blocked_count"] += int(vlm_safety_gate_enabled and not vlm_safety_gate_passed)
        target_bucket["target_visible_count"] += int(target_visible)
        target_bucket["target_name_match_count"] += int(target_name_match)
        target_bucket["validation_valid_count"] += int(validation_valid)
        if confidence is not None:
            target_bucket["confidences"].append(confidence)

    runs: list[dict[str, Any]] = []
    for summary in run_summaries:
        runs.append(
            {
                "run_id": summary.get("run_id"),
                "target_name": summary.get("target_name"),
                "task_instruction": summary.get("task_instruction"),
                "scene_image_path": summary.get("scene_image_path"),
                "scene_observation_path": summary.get("scene_observation_path"),
                "target_visible": summary.get("target_visible"),
                "target_location": summary.get("target_location"),
                "confidence": summary.get("confidence"),
                "target_name_match": summary.get("target_name_match"),
                "validation_valid": summary.get("validation_valid"),
                "rollout_executed": summary.get("rollout_executed"),
                "rollout_returncode": summary.get("rollout_returncode"),
                "rollout_finished": summary.get("rollout_finished"),
                "episode_saved": summary.get("episode_saved"),
                "hub_push_disabled": summary.get("hub_push_disabled"),
                "slow_loop_warning_detected": summary.get("slow_loop_warning_detected"),
                "rollout_timed_out": summary.get("rollout_timed_out"),
                "rollout_interrupted": summary.get("rollout_interrupted"),
                "rollout_process_terminated": summary.get("rollout_process_terminated"),
                "metadata_write_completed": summary.get("metadata_write_completed"),
                "vlm_safety_gate_enabled": summary.get("vlm_safety_gate_enabled"),
                "vlm_safety_gate_passed": summary.get("vlm_safety_gate_passed"),
                "vlm_safety_gate_reasons": summary.get("vlm_safety_gate_reasons"),
                "fps_override": summary.get("fps_override"),
                "episode_time_s_override": summary.get("episode_time_s_override"),
                "target_condition_passed_to_policy_input": summary.get("target_condition_passed_to_policy_input"),
                "policy_input_target_condition": summary.get("policy_input_target_condition"),
            }
        )

    targets_summary: dict[str, Any] = {}
    for target_name in sorted(targets):
        bucket = targets[target_name]
        target_confidences = bucket["confidences"]
        mean_confidence = sum(target_confidences) / len(target_confidences) if target_confidences else None
        targets_summary[target_name] = {
            "total_runs": bucket["total_runs"],
            "success_count": bucket["success_count"],
            "rollout_returncode_zero_count": bucket["rollout_returncode_zero_count"],
            "episode_saved_count": bucket["episode_saved_count"],
            "rollout_finished_count": bucket["rollout_finished_count"],
            "hub_push_disabled_count": bucket["hub_push_disabled_count"],
            "slow_loop_warning_count": bucket["slow_loop_warning_count"],
            "rollout_timed_out_count": bucket["rollout_timed_out_count"],
            "rollout_interrupted_count": bucket["rollout_interrupted_count"],
            "rollout_process_terminated_count": bucket["rollout_process_terminated_count"],
            "metadata_write_completed_count": bucket["metadata_write_completed_count"],
            "vlm_safety_gate_enabled_count": bucket["vlm_safety_gate_enabled_count"],
            "vlm_safety_gate_passed_count": bucket["vlm_safety_gate_passed_count"],
            "vlm_safety_gate_blocked_count": bucket["vlm_safety_gate_blocked_count"],
            "target_visible_count": bucket["target_visible_count"],
            "target_name_match_count": bucket["target_name_match_count"],
            "validation_valid_count": bucket["validation_valid_count"],
            "mean_confidence": mean_confidence,
            "run_ids": bucket["run_ids"],
        }

    summary = {
        "total_runs": total_runs,
        "success_count": success_count,
        "rollout_returncode_zero_count": rollout_returncode_zero_count,
        "episode_saved_count": episode_saved_count,
        "rollout_finished_count": rollout_finished_count,
        "hub_push_disabled_count": hub_push_disabled_count,
        "slow_loop_warning_count": slow_loop_warning_count,
        "rollout_timed_out_count": rollout_timed_out_count,
        "rollout_interrupted_count": rollout_interrupted_count,
        "rollout_process_terminated_count": rollout_process_terminated_count,
        "metadata_write_completed_count": metadata_write_completed_count,
        "vlm_safety_gate_enabled_count": vlm_safety_gate_enabled_count,
        "vlm_safety_gate_passed_count": vlm_safety_gate_passed_count,
        "vlm_safety_gate_blocked_count": vlm_safety_gate_blocked_count,
        "target_visible_count": target_visible_count,
        "target_name_match_count": target_name_match_count,
        "validation_valid_count": validation_valid_count,
        "targets": targets_summary,
        "runs": runs,
    }
    return summary


def _write_comparison_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# SO101 VLM rollout comparison summary",
        "",
        f"- total_runs: `{summary['total_runs']}`",
        f"- success_count: `{summary['success_count']}`",
        f"- rollout_returncode_zero_count: `{summary['rollout_returncode_zero_count']}`",
        f"- episode_saved_count: `{summary['episode_saved_count']}`",
        f"- rollout_finished_count: `{summary['rollout_finished_count']}`",
        f"- hub_push_disabled_count: `{summary['hub_push_disabled_count']}`",
        f"- slow_loop_warning_count: `{summary['slow_loop_warning_count']}`",
        f"- rollout_timed_out_count: `{summary['rollout_timed_out_count']}`",
        f"- rollout_interrupted_count: `{summary['rollout_interrupted_count']}`",
        f"- rollout_process_terminated_count: `{summary['rollout_process_terminated_count']}`",
        f"- metadata_write_completed_count: `{summary['metadata_write_completed_count']}`",
        f"- vlm_safety_gate_enabled_count: `{summary['vlm_safety_gate_enabled_count']}`",
        f"- vlm_safety_gate_passed_count: `{summary['vlm_safety_gate_passed_count']}`",
        f"- vlm_safety_gate_blocked_count: `{summary['vlm_safety_gate_blocked_count']}`",
        f"- target_visible_count: `{summary['target_visible_count']}`",
        f"- target_name_match_count: `{summary['target_name_match_count']}`",
        f"- validation_valid_count: `{summary['validation_valid_count']}`",
        "",
        "## Runs",
        "",
    ]
    for run in summary["runs"]:
        lines.extend(
            [
                f"- `{run['run_id']}`: target=`{run['target_name']}`, visible=`{run['target_visible']}`, match=`{run['target_name_match']}`, rollout=`{run['rollout_returncode']}`",
            ]
        )
    lines.extend(["", "## Targets", ""])
    for target_name, target_summary in summary["targets"].items():
        lines.extend(
            [
                f"### {target_name or '(empty)'}",
                f"- total_runs: `{target_summary['total_runs']}`",
                f"- success_count: `{target_summary['success_count']}`",
                f"- rollout_returncode_zero_count: `{target_summary['rollout_returncode_zero_count']}`",
                f"- episode_saved_count: `{target_summary['episode_saved_count']}`",
                f"- rollout_finished_count: `{target_summary['rollout_finished_count']}`",
                f"- hub_push_disabled_count: `{target_summary['hub_push_disabled_count']}`",
                f"- slow_loop_warning_count: `{target_summary['slow_loop_warning_count']}`",
                f"- rollout_timed_out_count: `{target_summary['rollout_timed_out_count']}`",
                f"- rollout_interrupted_count: `{target_summary['rollout_interrupted_count']}`",
                f"- rollout_process_terminated_count: `{target_summary['rollout_process_terminated_count']}`",
                f"- metadata_write_completed_count: `{target_summary['metadata_write_completed_count']}`",
                f"- vlm_safety_gate_enabled_count: `{target_summary['vlm_safety_gate_enabled_count']}`",
                f"- vlm_safety_gate_passed_count: `{target_summary['vlm_safety_gate_passed_count']}`",
                f"- vlm_safety_gate_blocked_count: `{target_summary['vlm_safety_gate_blocked_count']}`",
                f"- target_visible_count: `{target_summary['target_visible_count']}`",
                f"- target_name_match_count: `{target_summary['target_name_match_count']}`",
                f"- validation_valid_count: `{target_summary['validation_valid_count']}`",
                f"- mean_confidence: `{target_summary['mean_confidence']}`",
                f"- run_ids: `{', '.join(str(run_id) for run_id in target_summary['run_ids'])}`",
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def generate_comparison_summary(run_dirs: list[Path], output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = build_comparison_summary(run_dirs)
    summary["comparison_summary_json_path"] = str(output_dir / "comparison_summary.json")
    summary["comparison_summary_md_path"] = str(output_dir / "comparison_summary.md")
    (output_dir / "comparison_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "comparison_summary.md").write_text(_write_comparison_markdown(summary), encoding="utf-8")
    return summary


def compare_so101_vlm_rollout_metadata_runs(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare multiple SO101 VLM rollout metadata runs.")
    parser.add_argument("--run_dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args(argv)

    summary = generate_comparison_summary(args.run_dirs, args.output_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(summary["comparison_summary_json_path"])
    print(summary["comparison_summary_md_path"])
    return 0


if __name__ == "__main__":
    raise SystemExit(compare_so101_vlm_rollout_metadata_runs())
