from __future__ import annotations

import argparse
import json
import shlex
import subprocess
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from PIL import Image, ImageDraw

from lerobot.research.robot_real import capture_task_scene
from lerobot.research.so101_act_policy_safety_rollout import build_so101_act_policy_safety_rollout_payload
from lerobot.research.so101_target_condition import target_name_to_condition_metadata
from lerobot.research.so101_target_conditioned_policy_input import prepare_target_conditioned_observation_for_policy
from lerobot.research.so101_vlm_scene_observer import run_capture_so101_vlm_scene_observation

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROLLOUT_CONFIG = (
    REPO_ROOT
    / "configs"
    / "so101_lab"
    / "rollout"
    / "act_object_target_grasp_v1_10demo_200step_safety_rollout.json"
)
DEFAULT_VLM_CONFIG = REPO_ROOT / "configs" / "so101_lab" / "vlm" / "scene_observer_v1.json"
DEFAULT_CAMERA_CONFIG = REPO_ROOT / "results" / "camera_config.json"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "results" / "so101_lab" / "vlm_rollout_metadata"


def _parse_bool(value: str | bool | None) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _create_placeholder_scene_capture(
    *,
    scene_dir: Path,
    scene_name: str,
    camera_role: str,
    task_instruction: str,
) -> tuple[Path, Path]:
    scene_dir.mkdir(parents=True, exist_ok=True)
    image_path = scene_dir / f"{scene_name}.png"
    metadata_path = scene_dir / f"{scene_name}.json"

    image = Image.new("RGB", (1280, 720), color=(235, 235, 235))
    drawer = ImageDraw.Draw(image)
    drawer.text((48, 48), f"scene_name: {scene_name}", fill=(10, 10, 10))
    drawer.text((48, 96), f"camera_role: {camera_role}", fill=(10, 10, 10))
    drawer.text((48, 144), f"task_instruction: {task_instruction}", fill=(10, 10, 10))
    drawer.text((48, 192), "placeholder capture for metadata-only rollout prep", fill=(120, 40, 40))
    image.save(image_path)

    metadata = {
        "scene_name": scene_name,
        "camera_role": camera_role,
        "task_instruction": task_instruction,
        "target_object": task_instruction,
        "image_path": str(image_path),
        "captured_at": datetime.now().isoformat(),
        "capture_mode": "placeholder",
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return image_path, metadata_path


def _capture_scene_image(
    *,
    scene_dir: Path,
    scene_name: str,
    task_instruction: str,
    camera_role: str,
    camera_config: Path,
    scene_capture_mode: str,
) -> tuple[Path, Path, str]:
    if scene_capture_mode == "placeholder":
        image_path, metadata_path = _create_placeholder_scene_capture(
            scene_dir=scene_dir,
            scene_name=scene_name,
            camera_role=camera_role,
            task_instruction=task_instruction,
        )
        return image_path, metadata_path, "placeholder"

    if scene_capture_mode == "camera":
        capture_args = SimpleNamespace(
            camera_index=None,
            camera_role=camera_role,
            camera_config=str(camera_config),
            scene_name=scene_name,
            task_instruction=task_instruction,
            out_dir=str(scene_dir),
            save_immediately=True,
            headless=True,
        )
        image_path, metadata_path = capture_task_scene(capture_args)
        if image_path is None or metadata_path is None:
            raise RuntimeError("Camera scene capture did not produce image and metadata.")
        return Path(image_path), Path(metadata_path), "camera"

    raise ValueError(f"Unsupported scene_capture_mode: {scene_capture_mode}")


def _run_scene_observer(
    *,
    scene_image_path: Path,
    scene_observer_dir: Path,
    task_instruction: str,
    target_name: str | None,
    vlm_backend: str,
    vlm_config: Path,
    vlm_dry_run: bool,
) -> Path:
    scene_observer_dir.mkdir(parents=True, exist_ok=True)
    observer_argv = [
        "--task_instruction",
        task_instruction,
        "--target_name",
        target_name or "",
        "--image_path",
        str(scene_image_path),
        "--output_dir",
        str(scene_observer_dir),
        "--config_path",
        str(vlm_config),
    ]
    if vlm_dry_run or vlm_backend == "mock":
        observer_argv.append("--mock")
    else:
        observer_argv.extend(["--vlm_backend", vlm_backend])
    exit_code = run_capture_so101_vlm_scene_observation(observer_argv)
    if exit_code != 0:
        raise RuntimeError("Failed to capture SO101 VLM scene observation.")
    candidates = sorted(scene_observer_dir.glob("scene_observation_*/scene_observation.json"))
    if not candidates:
        raise FileNotFoundError("scene_observation.json was not generated.")
    return candidates[-1]


def _write_text_file(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _terminate_rollout_process(process: subprocess.Popen[str], *, kill: bool = False) -> tuple[bool, bool]:
    process_terminated = False
    process_killed = False
    try:
        if process.poll() is None:
            process.terminate()
            process_terminated = True
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                if kill:
                    try:
                        process.kill()
                        process_killed = True
                    except Exception:  # noqa: BLE001
                        process_killed = True
    except Exception:  # noqa: BLE001
        process_terminated = True
    return process_terminated, process_killed


def _run_rollout_command_candidate(command_argv: list[str], *, timeout_s: float | None) -> dict[str, Any]:
    result: dict[str, Any] = {
        "returncode": None,
        "stdout": "",
        "stderr": "",
        "timed_out": False,
        "interrupted": False,
        "exception_type": "",
        "exception_message": "",
        "process_terminated": False,
        "process_killed": False,
    }
    try:
        process = subprocess.Popen(  # nosec B603
            command_argv,
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
    except Exception as exc:  # noqa: BLE001
        result["exception_type"] = type(exc).__name__
        result["exception_message"] = str(exc)
        return result

    try:
        stdout, stderr = process.communicate(timeout=timeout_s)
        result["returncode"] = int(process.returncode or 0)
        result["stdout"] = stdout or ""
        result["stderr"] = stderr or ""
        return result
    except subprocess.TimeoutExpired as exc:
        result["timed_out"] = True
        result["exception_type"] = type(exc).__name__
        result["exception_message"] = str(exc)
        process_terminated, process_killed = _terminate_rollout_process(process, kill=True)
        result["process_terminated"] = process_terminated
        result["process_killed"] = process_killed
        try:
            stdout, stderr = process.communicate(timeout=5)
        except Exception:  # noqa: BLE001
            stdout, stderr = "", ""
        result["stdout"] = stdout or ""
        result["stderr"] = stderr or ""
        return result
    except KeyboardInterrupt as exc:
        result["interrupted"] = True
        result["exception_type"] = type(exc).__name__
        result["exception_message"] = "Interrupted by user"
        process_terminated, process_killed = _terminate_rollout_process(process, kill=True)
        result["process_terminated"] = process_terminated
        result["process_killed"] = process_killed
        try:
            stdout, stderr = process.communicate(timeout=5)
        except Exception:  # noqa: BLE001
            stdout, stderr = "", ""
        result["stdout"] = stdout or ""
        result["stderr"] = stderr or ""
        return result
    except Exception as exc:  # noqa: BLE001
        result["exception_type"] = type(exc).__name__
        result["exception_message"] = str(exc)
        process_terminated, process_killed = _terminate_rollout_process(process, kill=True)
        result["process_terminated"] = process_terminated
        result["process_killed"] = process_killed
        try:
            stdout, stderr = process.communicate(timeout=5)
        except Exception:  # noqa: BLE001
            stdout, stderr = "", ""
        result["stdout"] = stdout or ""
        result["stderr"] = stderr or ""
        return result


def _resolve_rollout_wall_timeout_s(
    *,
    requested_timeout_s: float | None,
    episode_time_s: float | None,
) -> float:
    if requested_timeout_s is not None:
        return float(requested_timeout_s)
    if episode_time_s is not None:
        return float(episode_time_s) + 30.0
    return 60.0


def _extract_vlm_scene_observation(scene_observation_payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(scene_observation_payload, dict):
        return {}
    observation = scene_observation_payload.get("vlm_scene_observation")
    if isinstance(observation, dict):
        return observation
    return scene_observation_payload


def _extract_requested_target_name(scene_observation_payload: dict[str, Any]) -> str | None:
    observation = _extract_vlm_scene_observation(scene_observation_payload)
    target_name = observation.get("target_name")
    if isinstance(target_name, str) and target_name.strip():
        return target_name.strip()
    top_level_target_name = scene_observation_payload.get("target_name")
    if isinstance(top_level_target_name, str) and top_level_target_name.strip():
        return top_level_target_name.strip()
    target_name_expected = scene_observation_payload.get("target_name_expected")
    if isinstance(target_name_expected, str) and target_name_expected.strip():
        return target_name_expected.strip()
    return None


def evaluate_vlm_safety_gate(
    scene_observation_payload: dict[str, Any],
    *,
    enable_vlm_safety_gate: bool,
    min_vlm_confidence: float,
    require_target_visible: bool,
    require_validation_valid: bool,
) -> dict[str, Any]:
    observation = _extract_vlm_scene_observation(scene_observation_payload)
    validation = scene_observation_payload.get("validation")
    if not isinstance(validation, dict):
        validation = observation.get("validation") if isinstance(observation.get("validation"), dict) else {}

    reasons: list[str] = []
    confidence_value = observation.get("confidence")
    confidence = float(confidence_value) if isinstance(confidence_value, (int, float)) else None
    target_visible = bool(observation.get("target_visible"))
    validation_valid = bool(validation.get("valid"))

    if enable_vlm_safety_gate:
        if require_validation_valid and not validation_valid:
            reasons.append("validation.valid is false")
        if require_target_visible and not target_visible:
            reasons.append("target_visible is false")
        if confidence is None:
            reasons.append("confidence is missing")
        elif confidence < float(min_vlm_confidence):
            reasons.append(f"confidence {confidence} < min_vlm_confidence {min_vlm_confidence}")

    passed = not enable_vlm_safety_gate or not reasons
    return {
        "vlm_safety_gate_enabled": enable_vlm_safety_gate,
        "vlm_safety_gate_passed": passed,
        "vlm_safety_gate_reasons": reasons,
        "min_vlm_confidence": float(min_vlm_confidence),
        "require_target_visible": require_target_visible,
        "require_validation_valid": require_validation_valid,
    }


def run_so101_act_rollout_with_vlm_metadata(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare ACT rollout metadata with a VLM scene observation.")
    parser.add_argument("--rollout_config", type=Path, default=DEFAULT_ROLLOUT_CONFIG)
    parser.add_argument("--task_instruction", required=True)
    parser.add_argument("--target_name", default=None)
    parser.add_argument("--scene_name", required=True)
    parser.add_argument("--vlm_backend", choices=("mock", "ollama", "pasaana"), default="mock")
    parser.add_argument("--vlm_config", type=Path, default=DEFAULT_VLM_CONFIG)
    parser.add_argument("--camera_role", default="overhead")
    parser.add_argument("--camera_config", type=Path, default=DEFAULT_CAMERA_CONFIG)
    parser.add_argument("--output_root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--dry_run", default="true")
    parser.add_argument("--scene_capture_mode", choices=("placeholder", "camera"), default="placeholder")
    parser.add_argument("--vlm_dry_run", default="true")
    parser.add_argument("--execute_rollout", default="false")
    parser.add_argument("--fps_override", type=int, default=None)
    parser.add_argument("--episode_time_s_override", type=int, default=None)
    parser.add_argument("--rollout_wall_timeout_s", type=float, default=None)
    parser.add_argument("--pass_target_condition_to_policy", default="false")
    parser.add_argument("--enable_vlm_safety_gate", default="false")
    parser.add_argument("--min_vlm_confidence", type=float, default=0.5)
    parser.add_argument("--require_target_visible", default="true")
    parser.add_argument("--require_validation_valid", default="true")
    args = parser.parse_args(argv)

    dry_run = _parse_bool(args.dry_run)
    vlm_dry_run = _parse_bool(args.vlm_dry_run)
    execute_rollout = _parse_bool(args.execute_rollout)
    pass_target_condition_to_policy = _parse_bool(args.pass_target_condition_to_policy)
    enable_vlm_safety_gate = _parse_bool(args.enable_vlm_safety_gate)
    require_target_visible = _parse_bool(args.require_target_visible)
    require_validation_valid = _parse_bool(args.require_validation_valid)
    run_id = f"vlm_rollout_metadata_{_timestamp()}"
    run_dir = Path(args.output_root) / run_id
    scene_dir = run_dir / "scene_images"
    observer_dir = run_dir / "scene_observer_runs"
    run_dir.mkdir(parents=True, exist_ok=True)

    scene_image_path, scene_metadata_path, capture_mode = _capture_scene_image(
        scene_dir=scene_dir,
        scene_name=args.scene_name,
        task_instruction=args.task_instruction,
        camera_role=args.camera_role,
        camera_config=args.camera_config,
        scene_capture_mode=args.scene_capture_mode,
    )
    scene_observation_path = _run_scene_observer(
        scene_image_path=scene_image_path,
        scene_observer_dir=observer_dir,
        task_instruction=args.task_instruction,
        target_name=args.target_name,
        vlm_backend=args.vlm_backend,
        vlm_config=args.vlm_config,
        vlm_dry_run=vlm_dry_run,
    )
    scene_observation_payload = json.loads(scene_observation_path.read_text(encoding="utf-8"))
    target_condition_metadata = target_name_to_condition_metadata(_extract_requested_target_name(scene_observation_payload))
    policy_input_observation = {
        "observation": {
            "state": [],
            "environment_state": [],
        }
    }
    if pass_target_condition_to_policy:
        policy_input_observation = prepare_target_conditioned_observation_for_policy(
            policy_input_observation,
            _extract_requested_target_name(scene_observation_payload),
        )
    vlm_safety_gate = evaluate_vlm_safety_gate(
        scene_observation_payload,
        enable_vlm_safety_gate=enable_vlm_safety_gate,
        min_vlm_confidence=float(args.min_vlm_confidence),
        require_target_visible=require_target_visible,
        require_validation_valid=require_validation_valid,
    )
    rollout_payload = build_so101_act_policy_safety_rollout_payload(config_path=args.rollout_config)
    rollout_command_argv = list(rollout_payload.get("command_argv", []))
    policy_input_features = rollout_payload.get("policy_input_features", {})
    policy_expects_target_condition = "observation.target_condition" in policy_input_features
    target_condition_passed_to_policy_input = bool(
        policy_expects_target_condition
        and pass_target_condition_to_policy
        and target_condition_metadata["target_condition_resolved"]
    )
    if args.episode_time_s_override is not None:
        rollout_command_argv = [
            arg
            if not arg.startswith("--dataset.episode_time_s=")
            else f"--dataset.episode_time_s={args.episode_time_s_override}"
            for arg in rollout_command_argv
        ]
    if args.fps_override is not None:
        rollout_command_argv = [
            arg if not arg.startswith("--fps=") else f"--fps={args.fps_override}"
            for arg in rollout_command_argv
        ]
    rollout_payload["command_argv"] = rollout_command_argv
    rollout_payload["command_candidate"] = shlex.join(rollout_command_argv)
    if args.episode_time_s_override is not None:
        rollout_payload["rollout"]["dataset"]["episode_time_s"] = args.episode_time_s_override
    if args.fps_override is not None:
        rollout_payload["rollout"]["dataset"]["fps"] = args.fps_override
    rollout_wall_timeout_s = _resolve_rollout_wall_timeout_s(
        requested_timeout_s=args.rollout_wall_timeout_s,
        episode_time_s=rollout_payload.get("rollout", {}).get("dataset", {}).get("episode_time_s"),
    )

    rollout_stdout_path = run_dir / "rollout_stdout.txt"
    rollout_stderr_path = run_dir / "rollout_stderr.txt"
    rollout_returncode: int | None = None
    rollout_executed = False
    rollout_skip_reason = ""
    rollout_timed_out = False
    rollout_interrupted = False
    rollout_exception_type = ""
    rollout_exception_message = ""
    rollout_process_terminated = False
    rollout_process_killed = False
    if dry_run:
        rollout_skip_reason = "dry_run is true"
        _write_text_file(rollout_stdout_path, f"rollout skipped: {rollout_skip_reason}\n")
        _write_text_file(rollout_stderr_path, "")
    elif not execute_rollout:
        rollout_skip_reason = "execute_rollout is false"
        _write_text_file(rollout_stdout_path, f"rollout skipped: {rollout_skip_reason}\n")
        _write_text_file(rollout_stderr_path, "")
    elif enable_vlm_safety_gate and not vlm_safety_gate["vlm_safety_gate_passed"]:
        rollout_skip_reason = "vlm_safety_gate_blocked"
        reasons_text = "; ".join(vlm_safety_gate["vlm_safety_gate_reasons"]) or "unknown reasons"
        _write_text_file(rollout_stdout_path, f"rollout skipped: {rollout_skip_reason}\n")
        _write_text_file(rollout_stderr_path, f"VLM safety gate blocked rollout: {reasons_text}\n")
    else:
        rollout_executed = True
        try:
            rollout_result = _run_rollout_command_candidate(rollout_command_argv, timeout_s=rollout_wall_timeout_s)
        except TypeError:
            rollout_result = _run_rollout_command_candidate(rollout_command_argv)
        if isinstance(rollout_result, tuple):
            rollout_returncode, rollout_stdout, rollout_stderr = rollout_result
            rollout_result = {
                "returncode": rollout_returncode,
                "stdout": rollout_stdout,
                "stderr": rollout_stderr,
                "timed_out": False,
                "interrupted": False,
                "exception_type": "",
                "exception_message": "",
                "process_terminated": False,
                "process_killed": False,
            }
        rollout_returncode = rollout_result["returncode"]
        rollout_timed_out = bool(rollout_result["timed_out"])
        rollout_interrupted = bool(rollout_result["interrupted"])
        rollout_exception_type = str(rollout_result["exception_type"])
        rollout_exception_message = str(rollout_result["exception_message"])
        rollout_process_terminated = bool(rollout_result["process_terminated"])
        rollout_process_killed = bool(rollout_result["process_killed"])
        rollout_stdout = str(rollout_result["stdout"])
        rollout_stderr = str(rollout_result["stderr"])
        _write_text_file(rollout_stdout_path, rollout_stdout)
        _write_text_file(rollout_stderr_path, rollout_stderr)
        if rollout_timed_out:
            rollout_skip_reason = ""
        elif rollout_interrupted:
            rollout_skip_reason = ""
        elif rollout_returncode not in (None, 0):
            rollout_skip_reason = "rollout command failed"

    metadata = {
        "run_id": run_id,
        "task_instruction": args.task_instruction,
        "target_name": args.target_name,
        "camera_role": args.camera_role,
        "camera_config": str(args.camera_config),
        "scene_name": args.scene_name,
        "scene_image_path": str(scene_image_path),
        "scene_metadata_path": str(scene_metadata_path),
        "scene_observation_path": str(scene_observation_path),
        "rollout_config": str(args.rollout_config),
        "rollout_command_candidate": rollout_payload.get("command_candidate", ""),
        "rollout_command_argv": rollout_command_argv,
        "execute_rollout": execute_rollout,
        "rollout_executed": rollout_executed,
        "rollout_returncode": rollout_returncode,
        "rollout_stdout_path": str(rollout_stdout_path),
        "rollout_stderr_path": str(rollout_stderr_path),
        "rollout_skip_reason": rollout_skip_reason,
        "rollout_wall_timeout_s": rollout_wall_timeout_s,
        "rollout_timed_out": rollout_timed_out,
        "rollout_interrupted": rollout_interrupted,
        "rollout_exception_type": rollout_exception_type,
        "rollout_exception_message": rollout_exception_message,
        "rollout_process_terminated": rollout_process_terminated,
        "rollout_process_killed": rollout_process_killed,
        "metadata_write_completed": False,
        "vlm_backend": args.vlm_backend,
        "requested_vlm_model": scene_observation_payload.get("requested_vlm_model"),
        "resolved_vlm_model": scene_observation_payload.get("resolved_vlm_model"),
        "vlm_model_normalized": scene_observation_payload.get("vlm_model_normalized", False),
        "requested_vlm_model_source": scene_observation_payload.get("requested_vlm_model_source"),
        "resolved_vlm_model_source": scene_observation_payload.get("resolved_vlm_model_source"),
        "vlm_affects_policy_input": True,
        "vlm_affects_action_directly": False,
        "pass_target_condition_to_policy": pass_target_condition_to_policy,
        "policy_expects_target_condition": policy_expects_target_condition,
        "target_condition_passed_to_policy_input": target_condition_passed_to_policy_input,
        "target_condition_missing_for_policy": bool(
            policy_expects_target_condition and not target_condition_passed_to_policy_input
        ),
        "policy_input_target_condition": policy_input_observation.get("observation", {}).get("target_condition"),
        "target_condition_source": target_condition_metadata["target_condition_source"],
        "target_condition": target_condition_metadata["target_condition"],
        "target_condition_names": target_condition_metadata["target_condition_names"],
        "target_condition_resolved": target_condition_metadata["target_condition_resolved"],
        "target_condition_error": target_condition_metadata["target_condition_error"],
        "scene_capture_mode": args.scene_capture_mode,
        "scene_capture_actual_mode": capture_mode,
        "vlm_dry_run": vlm_dry_run,
        "dry_run": dry_run,
        "fps_override": args.fps_override,
        "episode_time_s_override": args.episode_time_s_override,
        **vlm_safety_gate,
        "note": "VLM observation is logged for metadata only and does not affect ACT actions.",
        "created_at": datetime.now().isoformat(),
    }

    metadata_path = run_dir / "metadata.json"
    readme_path = run_dir / "README.md"
    metadata_write_completed = False
    try:
        metadata["metadata_write_completed"] = False
        metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        readme_path.write_text(
            "\n".join(
                [
                    "# SO101 ACT rollout with VLM metadata",
                    "",
                    f"- run_id: `{run_id}`",
                    f"- dry_run: `{dry_run}`",
                    f"- scene_capture_mode: `{args.scene_capture_mode}`",
                    f"- vlm_dry_run: `{vlm_dry_run}`",
                    f"- vlm_safety_gate_enabled: `{vlm_safety_gate['vlm_safety_gate_enabled']}`",
                    f"- vlm_safety_gate_passed: `{vlm_safety_gate['vlm_safety_gate_passed']}`",
                    f"- pass_target_condition_to_policy: `{pass_target_condition_to_policy}`",
                    f"- min_vlm_confidence: `{vlm_safety_gate['min_vlm_confidence']}`",
                    f"- scene_image_path: `{scene_image_path}`",
                    f"- scene_observation_path: `{scene_observation_path}`",
                    f"- rollout_config: `{args.rollout_config}`",
                    f"- execute_rollout: `{execute_rollout}`",
                    f"- rollout_executed: `{rollout_executed}`",
                    f"- rollout_wall_timeout_s: `{rollout_wall_timeout_s}`",
                    "",
                    "## Note",
                    "",
                    "VLM observation is logged for metadata only and does not affect ACT actions.",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        metadata_write_completed = True
    finally:
        metadata["metadata_write_completed"] = metadata_write_completed
        try:
            metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:  # noqa: BLE001
            metadata_write_completed = False
            metadata["metadata_write_completed"] = False

    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    print(metadata_path)
    print(readme_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_so101_act_rollout_with_vlm_metadata())
