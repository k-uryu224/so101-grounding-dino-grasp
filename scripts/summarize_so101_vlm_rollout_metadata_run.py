from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _read_text(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8")


def _detect_phrase(text: str, phrase: str) -> bool:
    return phrase in text


def build_audit_summary(run_dir: Path) -> dict[str, Any]:
    metadata_path = run_dir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"metadata.json not found: {metadata_path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    rollout_stdout_path = Path(metadata.get("rollout_stdout_path", run_dir / "rollout_stdout.txt"))
    rollout_stderr_path = Path(metadata.get("rollout_stderr_path", run_dir / "rollout_stderr.txt"))
    scene_observation_path_str = metadata.get("scene_observation_path", "")
    scene_observation_path = Path(scene_observation_path_str) if scene_observation_path_str else None
    scene_observation = {}
    if scene_observation_path is not None and scene_observation_path.exists():
        scene_observation = json.loads(scene_observation_path.read_text(encoding="utf-8"))

    stdout_text = _read_text(rollout_stdout_path)
    stderr_text = _read_text(rollout_stderr_path)
    combined_text = "\n".join([stdout_text, stderr_text])

    rollout_command_argv = metadata.get("rollout_command_argv", [])
    hub_push_disabled = any(arg == "--dataset.push_to_hub=false" for arg in rollout_command_argv)

    summary = {
        "run_id": metadata.get("run_id", run_dir.name),
        "target_name": metadata.get("target_name"),
        "task_instruction": metadata.get("task_instruction"),
        "scene_image_path": metadata.get("scene_image_path"),
        "scene_observation_path": metadata.get("scene_observation_path"),
        "target_visible": scene_observation.get("vlm_scene_observation", scene_observation).get("target_visible"),
        "target_location": scene_observation.get("vlm_scene_observation", scene_observation).get("target_location"),
        "confidence": scene_observation.get("vlm_scene_observation", scene_observation).get("confidence"),
        "target_name_match": scene_observation.get("target_name_match"),
        "validation_valid": scene_observation.get("validation", {}).get("valid"),
        "rollout_executed": metadata.get("rollout_executed"),
        "rollout_returncode": metadata.get("rollout_returncode"),
        "rollout_wall_timeout_s": metadata.get("rollout_wall_timeout_s"),
        "rollout_timed_out": metadata.get("rollout_timed_out"),
        "rollout_interrupted": metadata.get("rollout_interrupted"),
        "rollout_exception_type": metadata.get("rollout_exception_type"),
        "rollout_exception_message": metadata.get("rollout_exception_message"),
        "rollout_process_terminated": metadata.get("rollout_process_terminated"),
        "rollout_process_killed": metadata.get("rollout_process_killed"),
        "rollout_finished": _detect_phrase(combined_text, "Rollout finished"),
        "episode_saved": _detect_phrase(combined_text, "Episode saved"),
        "hub_push_disabled": hub_push_disabled,
        "slow_loop_warning_detected": _detect_phrase(combined_text, "Record loop is running slower"),
        "rollout_stdout_path": str(rollout_stdout_path),
        "rollout_stderr_path": str(rollout_stderr_path),
        "metadata_write_completed": metadata.get("metadata_write_completed"),
        "note": metadata.get("note", ""),
        "fps_override": metadata.get("fps_override"),
        "episode_time_s_override": metadata.get("episode_time_s_override"),
        "vlm_safety_gate_enabled": metadata.get("vlm_safety_gate_enabled"),
        "vlm_safety_gate_passed": metadata.get("vlm_safety_gate_passed"),
        "vlm_safety_gate_reasons": metadata.get("vlm_safety_gate_reasons", []),
        "min_vlm_confidence": metadata.get("min_vlm_confidence"),
        "require_target_visible": metadata.get("require_target_visible"),
        "require_validation_valid": metadata.get("require_validation_valid"),
        "target_condition_passed_to_policy_input": metadata.get("target_condition_passed_to_policy_input"),
        "policy_input_target_condition": metadata.get("policy_input_target_condition"),
    }

    audit_json_path = run_dir / "audit_summary.json"
    audit_md_path = run_dir / "audit_summary.md"
    audit_json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    audit_md_path.write_text(
        "\n".join(
            [
                "# SO101 VLM rollout audit summary",
                "",
                f"- run_id: `{summary['run_id']}`",
                f"- target_name: `{summary['target_name']}`",
                f"- task_instruction: `{summary['task_instruction']}`",
                f"- rollout_executed: `{summary['rollout_executed']}`",
                f"- rollout_returncode: `{summary['rollout_returncode']}`",
                f"- rollout_wall_timeout_s: `{summary['rollout_wall_timeout_s']}`",
                f"- rollout_timed_out: `{summary['rollout_timed_out']}`",
                f"- rollout_interrupted: `{summary['rollout_interrupted']}`",
                f"- rollout_exception_type: `{summary['rollout_exception_type']}`",
                f"- rollout_exception_message: `{summary['rollout_exception_message']}`",
                f"- rollout_process_terminated: `{summary['rollout_process_terminated']}`",
                f"- rollout_process_killed: `{summary['rollout_process_killed']}`",
                f"- rollout_finished: `{summary['rollout_finished']}`",
                f"- episode_saved: `{summary['episode_saved']}`",
                f"- slow_loop_warning_detected: `{summary['slow_loop_warning_detected']}`",
                f"- hub_push_disabled: `{summary['hub_push_disabled']}`",
                f"- metadata_write_completed: `{summary['metadata_write_completed']}`",
                f"- fps_override: `{summary['fps_override']}`",
                f"- episode_time_s_override: `{summary['episode_time_s_override']}`",
                f"- vlm_safety_gate_enabled: `{summary['vlm_safety_gate_enabled']}`",
                f"- vlm_safety_gate_passed: `{summary['vlm_safety_gate_passed']}`",
                f"- vlm_safety_gate_reasons: `{summary['vlm_safety_gate_reasons']}`",
                f"- min_vlm_confidence: `{summary['min_vlm_confidence']}`",
                f"- require_target_visible: `{summary['require_target_visible']}`",
                f"- require_validation_valid: `{summary['require_validation_valid']}`",
                f"- target_condition_passed_to_policy_input: `{summary['target_condition_passed_to_policy_input']}`",
                f"- policy_input_target_condition: `{summary['policy_input_target_condition']}`",
                "",
                "## Note",
                "",
                str(summary["note"]),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    summary["audit_summary_json_path"] = str(audit_json_path)
    summary["audit_summary_md_path"] = str(audit_md_path)
    return summary


def summarize_so101_vlm_rollout_metadata_run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize a SO101 VLM rollout metadata run.")
    parser.add_argument("--run_dir", type=Path, required=True)
    args = parser.parse_args(argv)

    summary = build_audit_summary(args.run_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(summary["audit_summary_json_path"])
    print(summary["audit_summary_md_path"])
    return 0


if __name__ == "__main__":
    raise SystemExit(summarize_so101_vlm_rollout_metadata_run())
