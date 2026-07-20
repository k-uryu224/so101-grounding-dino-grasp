from __future__ import annotations

import csv
from contextlib import nullcontext
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import ImageDraw
import pyarrow as pa
import torch
from PIL import Image
import pyarrow.parquet as pq
import pytest

from lerobot.configs.dataset import DatasetRecordConfig
import scripts.run_so101_act_rollout_with_vlm_metadata as run_so101_act_rollout_with_vlm_metadata_module
import scripts.compare_so101_vlm_rollout_metadata_runs as compare_so101_vlm_rollout_metadata_runs_module
import scripts.compare_so101_target_conditioned_rollout_trajectories as compare_so101_target_conditioned_rollout_trajectories_module
import scripts.analyze_so101_target_conditioned_action_dimensions as analyze_so101_target_conditioned_action_dimensions_module
import scripts.summarize_so101_vlm_rollout_metadata_run as summarize_so101_vlm_rollout_metadata_run_module
import scripts.build_so101_vlm_rollout_research_summary as build_so101_vlm_rollout_research_summary_module
import scripts.inspect_so101_dataset_episode_targets as inspect_so101_dataset_episode_targets_module
import scripts.build_so101_target_conditioned_dataset as build_so101_target_conditioned_dataset_module
import scripts.check_so101_target_conditioned_act_training_config as check_so101_target_conditioned_act_training_config_module
import scripts.check_so101_target_conditioned_act_checkpoint as check_so101_target_conditioned_act_checkpoint_module
import scripts.summarize_so101_target_conditioned_act_training_run as summarize_so101_target_conditioned_act_training_run_module
import scripts.check_so101_vlm_target_condition_to_policy_input as check_so101_vlm_target_condition_to_policy_input_module
import scripts.check_so101_target_condition_action_divergence as check_so101_target_condition_action_divergence_module
import scripts.check_so101_smolvla_dataset_schema as check_so101_smolvla_dataset_schema_module
import scripts.check_so101_target_direction_proxy as check_so101_target_direction_proxy_module
import scripts.run_so101_vlm_grounded_dry_run as run_so101_vlm_grounded_dry_run_module
import scripts.run_so101_vlm_primitive_reach as run_so101_vlm_primitive_reach_module
import scripts.record_so101_leader_primitive as record_so101_leader_primitive_module
import scripts.record_so101_smolvla_grasp_dataset as record_so101_smolvla_grasp_dataset_module
import lerobot.research.robot_real as robot_real_module
import lerobot.research.so101_lab as so101_lab_module
import lerobot.research.so101_vlm_scene_observer as so101_vlm_scene_observer_module
import lerobot.research.so101_vlm_grounded_dry_run as so101_vlm_grounded_dry_run_impl
import lerobot.research.so101_vlm_primitive_motion as so101_vlm_primitive_motion_module
import lerobot.research.so101_smolvla_grasp_dataset as so101_smolvla_grasp_dataset_module
from lerobot.research.so101_act_readiness import (
    AUDIT_COLUMNS as ACT_READINESS_COLUMNS,
    DEFAULT_OUTPUT_DIR as ACT_READINESS_OUTPUT_DIR,
    generate_so101_act_readiness_audit,
)
from lerobot.research.so101_act_dataset_prep import (
    ACT_DATASET_PREP_OUTPUT_DIR,
    generate_so101_act_dataset_prep_audit,
)
from lerobot.research.so101_act_smoke_train import (
    DEFAULT_OUTPUT_DIR as ACT_SMOKE_OUTPUT_DIR,
    generate_so101_act_smoke_train_plan,
)
from lerobot.research.so101_act_rollout_adapter import ensure_observation_environment_state, rollout_adapter_report
from lerobot.research.so101_act_policy_safety_rollout import (
    build_so101_act_policy_safety_rollout_payload,
    build_timestamped_dataset_root,
)
from lerobot.research.so101_target_condition import TARGET_NAMES, target_name_to_one_hot
from lerobot.research.so101_target_conditioned_observation_adapter import attach_target_condition_to_observation
from lerobot.research.so101_target_conditioned_policy_input import prepare_target_conditioned_observation_for_policy
from lerobot.rollout.strategies.core import resolve_episode_duration_seconds
from lerobot.rollout.strategies.sentry import (
    resolve_sentry_max_saved_episodes,
    should_submit_sentry_background_push,
)
from lerobot.research.so101_vlm_scene_observer import (
    build_vlm_scene_prompt,
    ensure_wrist_motor_block_observation_fields,
    parse_vlm_scene_response,
    resolve_vlm_endpoint,
    resolve_vlm_model,
    run_check_so101_vlm_pasaana_connection,
    run_vlm_scene_observer_batch,
    run_capture_so101_vlm_scene_observation,
    run_vlm_scene_observer_with_ollama,
    validate_scene_image_path,
    validate_vlm_scene_observation,
)
from lerobot.research.robot_real import build_capture_task_scene_parser, resolve_camera_index
from lerobot.research.vlm_client import OllamaVLMClient
from lerobot.research.so101_merged_dataset_prep import (
    generate_so101_merged_dataset_prep,
)
from lerobot.research.so101_lab import (
    EPISODE_QUALITY_TABLE_COLUMNS,
    SO101CameraSettings,
    SO101LabExperimentConfig,
    SO101MotionStep,
    SO101ObjectSettings,
    SO101MidReplayCaptureSettings,
    SO101ReplaySettings,
    SO101RobotSettings,
    build_episode_quality_row_from_baseline,
    build_episode_quality_row_from_summary,
    create_close_gripper_only_experiment_config,
    create_approach_only_experiment_config,
    create_default_experiment_config,
    create_forward_calibration_experiment_config,
    create_forward_only_experiment_config,
    create_grasp_check_object_experiment_config,
    create_grasp_check_object_aggressive_close_experiment_config,
    create_grasp_check_object_aggressive_experiment_config,
    create_grasp_check_object_big_approach_close_experiment_config,
    create_grasp_check_object_big_approach_experiment_config,
    create_grasp_check_no_object_targeted_experiment_config,
    create_grasp_experiment_config,
    create_replay_episode_experiment_config,
    create_reach_object_absolute_close_experiment_config,
    create_reach_object_absolute_experiment_config,
    create_reach_object_absolute_move_experiment_config,
    generate_episode_quality_table,
    create_open_close_gripper_experiment_config,
    create_open_gripper_only_experiment_config,
    load_experiment_config,
    run_experiment,
    save_experiment_config,
    validate_experiment_config,
)
from lerobot.research.so101_foundation_fit import AUDIT_COLUMNS, generate_so101_foundation_fit_audit


def test_default_config_round_trip(tmp_path):
    config = create_default_experiment_config(experiment_name="lab_share_ready", output_root=tmp_path / "runs")
    config_path = tmp_path / "config.json"
    save_experiment_config(config_path, config)

    loaded = load_experiment_config(config_path)

    assert loaded.experiment_name == "lab_share_ready"
    assert loaded.output_root == str(tmp_path / "runs")
    assert loaded.steps[0].action == "stop"
    assert loaded.steps[-1].action == "stop"


def test_run_experiment_dryrun_writes_summary_and_rows(tmp_path):
    config = SO101LabExperimentConfig(
        experiment_name="dryrun_smoke",
        task_instruction="Check the fixed action scaffold.",
        output_root=str(tmp_path / "results"),
        robot=SO101RobotSettings(backend="dryrun", enable_robot=False),
        camera=SO101CameraSettings(enabled=False),
        steps=(
            SO101MotionStep(name="left_check", action="left", repeat=1, settle_time_sec=0.0),
            SO101MotionStep(name="forward_check", action="forward", repeat=2, settle_time_sec=0.0),
        ),
    )

    summary = run_experiment(config, run_id="testrun")

    assert summary.success is True
    assert (tmp_path / "results" / "dryrun_smoke" / "testrun" / "config.json").exists()
    assert (tmp_path / "results" / "dryrun_smoke" / "testrun" / "logs" / "summary.json").exists()

    with open(summary.csv_path, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 3
    assert rows[0]["action"] == "left"
    assert rows[1]["repeat_index"] == "1"
    assert rows[2]["repeat_index"] == "2"

    payload = json.loads((tmp_path / "results" / "dryrun_smoke" / "testrun" / "logs" / "summary.json").read_text(encoding="utf-8"))
    assert payload["executed_rows"] == 3
    assert payload["success"] is True
    assert payload["robot_port"] == ""
    assert payload["configured_step_count"] == 2
    assert payload["successful_rows"] == 3
    assert payload["execution_phase_success"] is True
    assert payload["cleanup_success"] is True
    assert payload["motion_verification_status"] == "not_requested"
    assert payload["overall_status"] == "success"
    assert '"command_scale": 1.0' in payload["forward_command_scales_json"]


def test_run_experiment_with_dummy_camera_captures_images(tmp_path):
    config = SO101LabExperimentConfig(
        experiment_name="camera_smoke",
        task_instruction="Capture before and after images.",
        output_root=str(tmp_path / "results"),
        robot=SO101RobotSettings(backend="dryrun", enable_robot=False),
        camera=SO101CameraSettings(enabled=True, backend="dummy"),
        steps=(
            SO101MotionStep(name="stop_once", action="stop", repeat=1, settle_time_sec=0.0),
        ),
    )

    summary = run_experiment(config, run_id="camera-run")

    assert summary.success is True
    assert summary.initial_capture_path.endswith("scene_before_run.png")
    assert summary.final_capture_path.endswith("scene_after_run.png")
    assert (tmp_path / "results" / "camera_smoke" / "camera-run" / "captures" / "00_stop_once_r1_before.png").exists()
    assert (tmp_path / "results" / "camera_smoke" / "camera-run" / "captures" / "00_stop_once_r1_after.png").exists()
    assert (tmp_path / "results" / "camera_smoke" / "camera-run" / "captures" / "00_stop_once_r1_side_by_side.png").exists()
    assert (tmp_path / "results" / "camera_smoke" / "camera-run" / "captures" / "00_stop_once_r1_diff.png").exists()

    with open(summary.csv_path, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert rows[0]["motion_verification_reason"] != ""
    assert rows[0]["joint_motion_verification_reason"] != ""


def test_validate_experiment_config_flags_invalid_robot_port():
    config = SO101LabExperimentConfig(
        experiment_name="needs_port",
        task_instruction="Real robot should require an explicit port.",
        robot=SO101RobotSettings(backend="lerobot", enable_robot=True, robot_port=""),
        camera=SO101CameraSettings(enabled=False),
        steps=(SO101MotionStep(name="stop", action="stop"),),
    )

    issues = validate_experiment_config(config)

    assert any("robot.robot_port" in issue for issue in issues)


def test_validate_experiment_config_rejects_equal_gripper_values():
    config = SO101LabExperimentConfig(
        experiment_name="equal_gripper_values",
        task_instruction="invalid gripper config",
        robot=SO101RobotSettings(gripper_open_value=30.0, gripper_closed_value=30.0),
        camera=SO101CameraSettings(enabled=False),
        steps=(SO101MotionStep(name="stop", action="stop"),),
    )

    issues = validate_experiment_config(config)

    assert any("must differ" in issue for issue in issues)


def test_grasp_template_contains_gripper_steps():
    config = create_grasp_experiment_config()

    actions = [step.action for step in config.steps]

    assert "open_gripper" in actions
    assert "close_gripper" in actions
    assert [step.command_scale for step in config.steps if step.action == "forward"] == [0.4, 0.7]


def test_gripper_only_templates_have_expected_sequences():
    open_only = create_open_gripper_only_experiment_config()
    close_only = create_close_gripper_only_experiment_config()
    open_close = create_open_close_gripper_experiment_config()

    assert [step.action for step in open_only.steps] == ["stop", "open_gripper", "stop"]
    assert [step.action for step in close_only.steps] == ["stop", "close_gripper", "stop"]
    assert [step.action for step in open_close.steps] == ["stop", "open_gripper", "close_gripper", "stop"]


def test_forward_templates_have_expected_scales():
    forward_only = create_forward_only_experiment_config()
    calibration = create_forward_calibration_experiment_config()

    assert [step.action for step in forward_only.steps] == ["stop", "forward", "stop"]
    assert forward_only.steps[1].command_scale == 0.4
    assert [step.name for step in calibration.steps if step.action == "forward"] == [
        "forward_small",
        "forward_medium",
        "forward_candidate",
    ]
    assert [step.command_scale for step in calibration.steps if step.action == "forward"] == [0.4, 0.7, 1.0]


def test_targeted_approach_templates_have_expected_sequences():
    approach_only = create_approach_only_experiment_config()
    targeted = create_grasp_check_no_object_targeted_experiment_config()
    object_targeted = create_grasp_check_object_experiment_config()
    aggressive = create_grasp_check_object_aggressive_experiment_config()
    aggressive_close = create_grasp_check_object_aggressive_close_experiment_config()
    big_approach = create_grasp_check_object_big_approach_experiment_config()
    big_approach_close = create_grasp_check_object_big_approach_close_experiment_config()
    absolute_demo = create_reach_object_absolute_experiment_config()
    absolute_demo_close = create_reach_object_absolute_close_experiment_config()
    absolute_move = create_reach_object_absolute_move_experiment_config()

    assert [step.name for step in approach_only.steps] == [
        "preflight_stop",
        "open_gripper_check",
        "approach_pregrasp_stage_1",
        "approach_pregrasp_stage_2",
        "post_approach_stop",
    ]
    assert [step.command_scale for step in approach_only.steps if step.action == "forward"] == [0.4, 0.7]
    assert [step.action for step in targeted.steps] == ["stop", "open_gripper", "forward", "forward", "close_gripper", "stop"]
    assert [step.action for step in object_targeted.steps] == ["stop", "open_gripper", "forward", "forward", "close_gripper", "stop"]
    assert object_targeted.object.present is True
    assert object_targeted.object.operator_visual_check_required is True
    assert [step.command_scale for step in aggressive.steps if step.action == "forward"] == [0.7, 0.7, 0.7, 0.7]
    assert [step.action for step in aggressive.steps] == ["stop", "open_gripper", "forward", "forward", "forward", "forward", "stop"]
    assert [step.action for step in aggressive_close.steps] == ["stop", "open_gripper", "forward", "forward", "forward", "forward", "close_gripper", "stop"]
    assert aggressive.aggressive_approach_enabled is True
    assert [step.action for step in big_approach.steps] == ["stop", "open_gripper", "forward", "stop"]
    assert big_approach.steps[2].relative_deltas == {
        "elbow_flex.pos": -6.0,
        "shoulder_lift.pos": 6.0,
        "wrist_flex.pos": 3.5,
    }
    assert big_approach.steps[2].max_relative_target == 8.0
    assert [step.action for step in big_approach_close.steps] == ["stop", "open_gripper", "forward", "close_gripper", "stop"]
    assert [step.action for step in absolute_demo.steps] == ["stop", "open_gripper", "reach_object_pose", "stop"]
    assert absolute_demo.steps[2].absolute_targets == {
        "shoulder_pan.pos": 0.5,
        "shoulder_lift.pos": -96.0,
        "elbow_flex.pos": 92.0,
        "wrist_flex.pos": 71.5,
        "wrist_roll.pos": 3.5,
        "gripper.pos": 32.0,
    }
    assert absolute_demo.steps[2].observation_checkpoints_sec == (0.5, 1.0, 2.0)
    assert [step.action for step in absolute_demo_close.steps] == ["stop", "open_gripper", "reach_object_pose", "close_gripper", "stop"]
    assert [step.action for step in absolute_move.steps] == ["stop", "reach_object_pose", "stop"]
    assert absolute_move.robot.skip_motor_check is True
    assert absolute_move.robot.max_relative_target is None


def test_replay_template_has_expected_fields():
    config = create_replay_episode_experiment_config()

    assert config.mode == "replay_episode"
    assert config.replay.enabled is True
    assert config.replay.source == "lerobot_replay"
    assert config.replay.requires_gripper is False
    assert config.replay.mid_replay_capture.enabled is False
    assert config.replay.mid_replay_capture.count == 3
    assert config.replay.mid_replay_capture.timing == "evenly_spaced_during_replay"
    assert config.replay.mid_replay_capture.fractions == ()
    assert config.replay.mid_replay_capture.start_delay_s == 0.0
    assert config.replay.mid_replay_capture.capture_interval_s == 0.5
    assert config.replay.mid_replay_capture.max_candidates == 30
    assert config.replay.mid_replay_capture.timeout_s == 60.0
    assert config.robot.skip_motor_check is True
    assert config.steps == ()


def test_load_replay_config_accepts_matching_alias_keys(tmp_path):
    config_path = tmp_path / "replay_alias_ok.json"
    config_path.write_text(
        json.dumps(
            {
                "experiment_name": "replay_alias_ok",
                "task_instruction": "alias check",
                "mode": "replay_episode",
                "robot": {
                    "backend": "lerobot",
                    "enable_robot": True,
                    "robot_port": "/dev/mock",
                },
                "replay": {
                    "enabled": True,
                    "dataset_repo_id": "user/mock-dataset",
                    "repo_id": "user/mock-dataset",
                    "local_dataset_path": "results/dataset",
                    "root": "results/dataset",
                    "dataset_root": "results/dataset",
                    "episode_index": 2,
                    "episode": 2,
                    "fps": 30,
                    "arm_only": True,
                    "exclude_action_keys": ["gripper.pos"],
                },
                "steps": [],
            }
        ),
        encoding="utf-8",
    )

    loaded = load_experiment_config(config_path)

    assert loaded.replay.dataset_repo_id == "user/mock-dataset"
    assert loaded.replay.local_dataset_path == "results/dataset"
    assert loaded.replay.episode_index == 2
    assert loaded.replay.arm_only is True
    assert loaded.replay.exclude_action_keys == ("gripper.pos",)


def test_load_replay_config_rejects_mismatched_root_alias_keys(tmp_path):
    config_path = tmp_path / "replay_root_alias_bad.json"
    config_path.write_text(
        json.dumps(
            {
                "experiment_name": "replay_root_alias_bad",
                "task_instruction": "alias mismatch",
                "mode": "replay_episode",
                "replay": {
                    "enabled": True,
                    "dataset_repo_id": "user/mock-dataset",
                    "local_dataset_path": "results/dataset-a",
                    "root": "results/dataset-b",
                },
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="replay dataset root keys mismatch"):
        load_experiment_config(config_path)


def test_load_replay_config_rejects_mismatched_repo_alias_keys(tmp_path):
    config_path = tmp_path / "replay_repo_alias_bad.json"
    config_path.write_text(
        json.dumps(
            {
                "experiment_name": "replay_repo_alias_bad",
                "task_instruction": "alias mismatch",
                "mode": "replay_episode",
                "replay": {
                    "enabled": True,
                    "dataset_repo_id": "user/mock-dataset-a",
                    "repo_id": "user/mock-dataset-b",
                },
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="replay dataset repo keys mismatch"):
        load_experiment_config(config_path)


def test_load_replay_config_rejects_mismatched_episode_alias_keys(tmp_path):
    config_path = tmp_path / "replay_episode_alias_bad.json"
    config_path.write_text(
        json.dumps(
            {
                "experiment_name": "replay_episode_alias_bad",
                "task_instruction": "alias mismatch",
                "mode": "replay_episode",
                "replay": {
                    "enabled": True,
                    "dataset_repo_id": "user/mock-dataset",
                    "episode_index": 2,
                    "episode": 3,
                },
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="replay episode keys mismatch"):
        load_experiment_config(config_path)


def test_validate_experiment_config_blocks_object_runs_without_visual_check():
    config = SO101LabExperimentConfig(
        experiment_name="object_run_needs_visual_check",
        task_instruction="object grasp safety gate",
        robot=SO101RobotSettings(),
        camera=SO101CameraSettings(enabled=False),
        object=SO101ObjectSettings(
            present=True,
            description="small soft object",
            operator_visual_check_required=True,
            operator_visual_check=False,
        ),
        steps=(SO101MotionStep(name="stop", action="stop"),),
    )

    issues = validate_experiment_config(config)

    assert any("object.operator_visual_check" in issue for issue in issues)


def test_validate_experiment_config_blocks_gripper_replay_when_skip_motor_check_enabled():
    config = SO101LabExperimentConfig(
        experiment_name="replay_grasp_blocked",
        task_instruction="block grasp replay with missing gripper motor",
        mode="replay_episode",
        robot=SO101RobotSettings(
            backend="lerobot",
            enable_robot=True,
            robot_port="/dev/mock",
            robot_id="so101_follower",
            skip_motor_check=True,
        ),
        camera=SO101CameraSettings(enabled=False),
        replay=SO101ReplaySettings(
            enabled=True,
            dataset_repo_id="user/mock-dataset",
            episode_index=0,
            requires_gripper=True,
        ),
        steps=(),
    )

    issues = validate_experiment_config(config)

    assert any("replay.requires_gripper" in issue for issue in issues)


def test_run_replay_experiment_records_summary_and_artifacts(tmp_path, monkeypatch):
    class _FakeRobot:
        def __init__(self):
            self.read_count = 0

        def get_observation(self):
            self.read_count += 1
            shoulder_pan = 1.0 if self.read_count < 2 else 4.0
            return {
                "shoulder_pan.pos": shoulder_pan,
                "shoulder_lift.pos": -70.0,
                "elbow_flex.pos": 30.0,
                "wrist_flex.pos": 60.0,
                "wrist_roll.pos": 5.0,
                "gripper.pos": 35.0,
            }

    class _FakeExecutor:
        def __init__(self):
            self.robot = _FakeRobot()

        def disconnect(self):
            return None

    class _SequenceCamera:
        def __init__(self):
            self.frame_index = 0

        def capture(self, out_path: str) -> str:
            image = Image.new("RGB", (40, 40), color=(255, 255, 255))
            if self.frame_index % 2 == 1:
                for x in range(10, 30):
                    for y in range(10, 30):
                        image.putpixel((x, y), (0, 0, 0))
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            image.save(out_path)
            self.frame_index += 1
            return out_path

        def diagnostics(self):
            return {"backend": "sequence"}

    class _FakeClock:
        def __init__(self):
            self.now = 0.0

        def perf_counter(self):
            return self.now

        def sleep(self, seconds):
            self.now += max(seconds, 0.2)

    class _FakePopen:
        def __init__(self, *args, **kwargs):
            self.returncode = None
            self._stdout = "replay ok\n"
            self._stderr = ""

        def poll(self):
            if clock.now >= 1.0:
                self.returncode = 0
                return 0
            return None

        def communicate(self):
            self.returncode = 0
            return self._stdout, self._stderr

        def kill(self):
            self.returncode = -9

    clock = _FakeClock()
    monkeypatch.setattr(so101_lab_module, "_build_executor", lambda settings: _FakeExecutor())
    monkeypatch.setattr(so101_lab_module, "_build_camera", lambda settings, executor: _SequenceCamera())
    monkeypatch.setattr(so101_lab_module.subprocess, "Popen", _FakePopen)
    monkeypatch.setattr(so101_lab_module.time, "perf_counter", clock.perf_counter)
    monkeypatch.setattr(so101_lab_module.time, "sleep", clock.sleep)

    config = SO101LabExperimentConfig(
        experiment_name="replay_wrapper_smoke",
        task_instruction="Check replay wrapper metadata persistence.",
        mode="replay_episode",
        output_root=str(tmp_path / "results"),
        robot=SO101RobotSettings(
            backend="lerobot",
            enable_robot=True,
            robot_port="/dev/mock",
            robot_id="so101_follower",
            robot_type="so101_follower",
            skip_motor_check=True,
            max_relative_target=None,
        ),
        camera=SO101CameraSettings(enabled=True, backend="dummy", require_motion_detection=False),
        replay=SO101ReplaySettings(
            enabled=True,
            dataset_repo_id="user/mock-dataset",
            episode_index=2,
            local_dataset_path=str(tmp_path / "dataset"),
            source="lerobot_replay",
            capture_before=True,
            capture_after=True,
            save_replay_stdout=True,
            save_replay_stderr=True,
            requires_gripper=False,
            arm_only=True,
            exclude_action_keys=("gripper.pos",),
        ),
        steps=(),
    )

    summary = run_experiment(config, run_id="replay-run")
    payload = json.loads(Path(summary.summary_path).read_text(encoding="utf-8"))
    with open(summary.csv_path, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert summary.success is True
    assert payload["camera_setup"] == "single_camera"
    assert payload["primary_camera_role"] == "overhead"
    assert payload["replay_enabled"] is True
    assert payload["replay_dataset_repo_id"] == "user/mock-dataset"
    assert payload["replay_resolved_dataset_repo_id"] == "user/mock-dataset"
    assert payload["replay_resolved_dataset_root"] == str(tmp_path / "dataset")
    assert payload["replay_episode_index"] == 2
    assert payload["replay_resolved_episode"] == 2
    assert payload["replay_resolved_fps"] == 30
    assert payload["replay_arm_only"] is True
    assert payload["replay_excluded_action_keys"] == ["gripper.pos"]
    assert payload["replay_gripper_action_is_task_objective"] is False
    assert payload["replay_gripper_action_present"] is None
    assert payload["replay_action_filter_requested"] is True
    assert payload["replay_action_filter_enforced"] is False
    assert "not enforced during replay" in payload["replay_action_filter_note"]
    assert payload["mid_replay_capture_enabled"] is False
    assert payload["mid_replay_capture_count"] == 0
    assert payload["replay_return_code"] == 0
    assert Path(payload["replay_stdout_path"]).read_text(encoding="utf-8") == "replay ok\n"
    assert Path(payload["replay_stderr_path"]).read_text(encoding="utf-8") == ""
    assert payload["initial_capture_path"].endswith("scene_before_run.png")
    assert payload["final_capture_path"].endswith("scene_after_run.png")
    assert rows[0]["action"] == "replay_episode"
    assert rows[0]["command_payload_json"] != ""


def test_replay_episode_config_loads_multi_camera_settings():
    loaded = load_experiment_config(Path("configs/so101_lab/replay_episode.json"))

    assert loaded.mode == "replay_episode"
    assert len(loaded.cameras) == 2
    assert loaded.primary_camera_role == "wrist"
    assert loaded.cameras[0].camera_role == "wrist"
    assert loaded.cameras[0].camera_index == 0
    assert loaded.cameras[1].camera_role == "overhead"
    assert loaded.cameras[1].camera_index == 1
    assert loaded.replay.mid_replay_capture.enabled is True
    assert loaded.replay.mid_replay_capture.count == 5
    assert loaded.replay.mid_replay_capture.timing == "fractional_replay_time"
    assert loaded.replay.mid_replay_capture.fractions == (0.2, 0.4, 0.6, 0.78, 0.92)
    assert loaded.replay.mid_replay_capture.start_delay_s == 3.0
    assert loaded.replay.mid_replay_capture.capture_interval_s == 0.5
    assert loaded.replay.mid_replay_capture.max_candidates == 30
    assert loaded.replay.mid_replay_capture.timeout_s == 40.0
    assert loaded.replay.mid_replay_capture.roles == ("wrist", "overhead")
    assert loaded.target_condition.enabled is True
    assert loaded.target_condition.target_label == "pen"
    assert loaded.target_condition.target_instruction == "grasp the pen"
    assert loaded.target_condition.distractor_labels == ("white_box",)
    assert loaded.target_condition.target_condition_type == "target_label"
    assert loaded.target_condition.multi_object_scene is True
    assert loaded.target_condition.wrong_object_evaluation is True


def test_run_replay_experiment_records_multi_camera_artifacts(tmp_path, monkeypatch):
    class _FakeRobot:
        def __init__(self):
            self.read_count = 0

        def get_observation(self):
            self.read_count += 1
            shoulder_pan = 1.0 if self.read_count < 2 else 4.0
            return {
                "shoulder_pan.pos": shoulder_pan,
                "shoulder_lift.pos": -70.0,
                "elbow_flex.pos": 30.0,
                "wrist_flex.pos": 60.0,
                "wrist_roll.pos": 5.0,
                "gripper.pos": 35.0,
            }

    class _FakeExecutor:
        def __init__(self):
            self.robot = _FakeRobot()

        def disconnect(self):
            return None

    class _SequenceCamera:
        def __init__(self, role: str):
            self.role = role
            self.frame_index = 0

        def capture(self, out_path: str) -> str:
            image = Image.new("RGB", (40, 40), color=(255, 255, 255))
            if self.role == "wrist":
                fill = (0, 0, 0) if self.frame_index % 2 == 1 else (255, 255, 255)
            else:
                fill = (255, 0, 0) if self.frame_index % 2 == 1 else (255, 255, 255)
            if self.frame_index % 2 == 1:
                for x in range(10, 30):
                    for y in range(10, 30):
                        image.putpixel((x, y), fill)
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            image.save(out_path)
            self.frame_index += 1
            return out_path

        def diagnostics(self):
            return {"backend": "sequence", "camera_role": self.role}

    class _FakeClock:
        def __init__(self):
            self.now = 0.0

        def perf_counter(self):
            return self.now

        def sleep(self, seconds):
            self.now += max(seconds, 0.2)

    class _FakePopen:
        def __init__(self, *args, **kwargs):
            self.returncode = None
            self._stdout = "replay ok\n"
            self._stderr = ""

        def poll(self):
            if clock.now >= 1.0:
                self.returncode = 0
                return 0
            return None

        def communicate(self):
            self.returncode = 0
            return self._stdout, self._stderr

        def kill(self):
            self.returncode = -9

    clock = _FakeClock()
    fake_cameras = {"wrist": _SequenceCamera("wrist"), "overhead": _SequenceCamera("overhead")}
    monkeypatch.setattr(so101_lab_module, "_build_executor", lambda settings: _FakeExecutor())
    monkeypatch.setattr(
        so101_lab_module,
        "_build_camera",
        lambda settings, executor: fake_cameras[settings.camera_role],
    )
    monkeypatch.setattr(
        so101_lab_module.subprocess,
        "Popen",
        _FakePopen,
    )
    monkeypatch.setattr(so101_lab_module.time, "perf_counter", clock.perf_counter)
    monkeypatch.setattr(so101_lab_module.time, "sleep", clock.sleep)

    config = SO101LabExperimentConfig(
        experiment_name="replay_wrapper_multi_camera_smoke",
        task_instruction="Check multi-camera replay wrapper metadata persistence.",
        mode="replay_episode",
        output_root=str(tmp_path / "results"),
        robot=SO101RobotSettings(
            backend="lerobot",
            enable_robot=True,
            robot_port="/dev/mock",
            robot_id="so101_follower",
            robot_type="so101_follower",
            skip_motor_check=True,
            max_relative_target=None,
        ),
        camera=SO101CameraSettings(enabled=True, backend="opencv", camera_index=0, camera_role="wrist", require_motion_detection=False),
        cameras=(
            SO101CameraSettings(enabled=True, backend="opencv", camera_index=0, camera_role="wrist", require_motion_detection=False),
            SO101CameraSettings(enabled=True, backend="opencv", camera_index=1, camera_role="overhead", require_motion_detection=False),
        ),
        primary_camera_role="wrist",
        replay=SO101ReplaySettings(
            enabled=True,
            dataset_repo_id="user/mock-dataset",
            episode_index=2,
            local_dataset_path=str(tmp_path / "dataset"),
            source="lerobot_replay",
            capture_before=True,
            capture_after=True,
            save_replay_stdout=True,
            save_replay_stderr=True,
            requires_gripper=False,
            arm_only=True,
            exclude_action_keys=("gripper.pos",),
        ),
        steps=(),
    )

    summary = run_experiment(config, run_id="replay-multi-run")
    payload = json.loads(Path(summary.summary_path).read_text(encoding="utf-8"))

    assert summary.success is True
    assert payload["camera_setup"] == "multi_camera"
    assert payload["primary_camera_role"] == "wrist"
    assert payload["primary_camera_index"] == 0
    assert payload["mid_replay_capture_enabled"] is False
    assert payload["mid_replay_capture_count"] == 0
    assert payload["mid_replay_capture_roles_json"] == ""
    assert payload["mid_replay_artifacts_json"] == ""
    assert "wrist" in payload["camera_roles_json"]
    assert "overhead" in payload["camera_roles_json"]
    camera_artifacts = json.loads(payload["camera_artifacts_json"])
    assert camera_artifacts["wrist"]["scene_before"].endswith("captures/wrist/scene_before_run.png")
    assert camera_artifacts["wrist"]["scene_after"].endswith("captures/wrist/scene_after_run.png")
    assert camera_artifacts["wrist"]["side_by_side"].endswith("captures/wrist/00_replay_wrapper_side_by_side.png")
    assert camera_artifacts["wrist"]["diff"].endswith("captures/wrist/00_replay_wrapper_diff.png")
    assert camera_artifacts["overhead"]["scene_before"].endswith("captures/overhead/scene_before_run.png")
    assert camera_artifacts["overhead"]["scene_after"].endswith("captures/overhead/scene_after_run.png")
    assert camera_artifacts["overhead"]["side_by_side"].endswith("captures/overhead/00_replay_wrapper_side_by_side.png")
    assert camera_artifacts["overhead"]["diff"].endswith("captures/overhead/00_replay_wrapper_diff.png")
    assert Path(payload["initial_capture_path"]).name == "scene_before_run.png"
    assert Path(payload["final_capture_path"]).name == "scene_after_run.png"
    assert Path(payload["initial_capture_path"]).parent.name == "captures"
    assert (tmp_path / "results" / "replay_wrapper_multi_camera_smoke" / "replay-multi-run" / "captures" / "scene_before_run.png").exists()
    assert (tmp_path / "results" / "replay_wrapper_multi_camera_smoke" / "replay-multi-run" / "captures" / "scene_after_run.png").exists()
    assert (tmp_path / "results" / "replay_wrapper_multi_camera_smoke" / "replay-multi-run" / "captures" / "00_replay_wrapper_side_by_side.png").exists()
    assert (tmp_path / "results" / "replay_wrapper_multi_camera_smoke" / "replay-multi-run" / "captures" / "00_replay_wrapper_diff.png").exists()
    assert (tmp_path / "results" / "replay_wrapper_multi_camera_smoke" / "replay-multi-run" / "captures" / "wrist" / "scene_before_run.png").exists()
    assert (tmp_path / "results" / "replay_wrapper_multi_camera_smoke" / "replay-multi-run" / "captures" / "overhead" / "scene_after_run.png").exists()
    with open(summary.csv_path, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["action"] == "replay_episode"


def test_run_replay_experiment_records_mid_replay_artifacts(tmp_path, monkeypatch):
    class _FakeRobot:
        def get_observation(self):
            return {
                "shoulder_pan.pos": 1.0,
                "shoulder_lift.pos": -70.0,
                "elbow_flex.pos": 30.0,
                "wrist_flex.pos": 60.0,
                "wrist_roll.pos": 5.0,
                "gripper.pos": 35.0,
            }

    class _FakeExecutor:
        def __init__(self):
            self.robot = _FakeRobot()

        def disconnect(self):
            return None

    class _SequenceCamera:
        def __init__(self, role: str):
            self.role = role
            self.frame_index = 0

        def capture(self, out_path: str) -> str:
            image = Image.new("RGB", (40, 40), color=(255, 255, 255))
            fill = (0, 0, 255) if self.role == "wrist" else (0, 255, 0)
            if self.frame_index % 2 == 1:
                for x in range(10, 30):
                    for y in range(10, 30):
                        image.putpixel((x, y), fill)
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            image.save(out_path)
            self.frame_index += 1
            return out_path

        def diagnostics(self):
            return {"backend": "sequence", "camera_role": self.role}

    class _FakeClock:
        def __init__(self):
            self.now = 0.0

        def perf_counter(self):
            return self.now

        def sleep(self, seconds):
            self.now += max(seconds, 0.2)

    class _FakePopen:
        def __init__(self, *args, **kwargs):
            self.returncode = None
            self._stdout = "replay ok\n"
            self._stderr = ""

        def poll(self):
            if clock.now >= 1.0:
                self.returncode = 0
                return 0
            return None

        def communicate(self):
            self.returncode = 0
            return self._stdout, self._stderr

        def kill(self):
            self.returncode = -9

    clock = _FakeClock()
    fake_cameras = {"wrist": _SequenceCamera("wrist"), "overhead": _SequenceCamera("overhead")}
    monkeypatch.setattr(so101_lab_module, "_build_executor", lambda settings: _FakeExecutor())
    monkeypatch.setattr(
        so101_lab_module,
        "_build_camera",
        lambda settings, executor: fake_cameras[settings.camera_role],
    )
    monkeypatch.setattr(so101_lab_module.subprocess, "Popen", _FakePopen)
    monkeypatch.setattr(so101_lab_module.time, "perf_counter", clock.perf_counter)
    monkeypatch.setattr(so101_lab_module.time, "sleep", clock.sleep)

    config = SO101LabExperimentConfig(
        experiment_name="replay_wrapper_mid_camera_smoke",
        task_instruction="Check mid replay capture wrapper metadata persistence.",
        mode="replay_episode",
        output_root=str(tmp_path / "results"),
        robot=SO101RobotSettings(
            backend="lerobot",
            enable_robot=True,
            robot_port="/dev/mock",
            robot_id="so101_follower",
            robot_type="so101_follower",
            skip_motor_check=True,
            max_relative_target=None,
        ),
        camera=SO101CameraSettings(enabled=True, backend="opencv", camera_index=0, camera_role="wrist", require_motion_detection=False),
        cameras=(
            SO101CameraSettings(enabled=True, backend="opencv", camera_index=0, camera_role="wrist", require_motion_detection=False),
            SO101CameraSettings(enabled=True, backend="opencv", camera_index=1, camera_role="overhead", require_motion_detection=False),
        ),
        primary_camera_role="wrist",
        replay=SO101ReplaySettings(
            enabled=True,
            dataset_repo_id="user/mock-dataset",
            episode_index=2,
            local_dataset_path=str(tmp_path / "dataset"),
            source="lerobot_replay",
            capture_before=True,
            capture_after=True,
            save_replay_stdout=True,
            save_replay_stderr=True,
            requires_gripper=False,
            arm_only=True,
            exclude_action_keys=("gripper.pos",),
            mid_replay_capture=SO101MidReplayCaptureSettings(enabled=True, count=3, roles=("wrist", "overhead")),
        ),
        steps=(),
    )

    summary = run_experiment(config, run_id="replay-mid-run")
    payload = json.loads(Path(summary.summary_path).read_text(encoding="utf-8"))
    mid_artifacts = json.loads(payload["mid_replay_artifacts_json"])

    assert summary.success is True
    assert payload["mid_replay_capture_enabled"] is True
    assert payload["mid_replay_capture_count"] == 3
    assert payload["mid_replay_capture_timing"] == "evenly_spaced_during_replay"
    assert payload["mid_replay_capture_fractions_json"] == ""
    assert payload["mid_replay_capture_start_delay_s"] == 0.0
    assert payload["mid_replay_capture_max_candidates"] == 30
    assert payload["mid_replay_capture_candidate_count"] == 0
    assert payload["mid_replay_capture_interval_s"] == 0.5
    assert payload["mid_replay_capture_timeout_s"] == 60.0
    assert payload["mid_replay_capture_timed_out"] is False
    assert payload["mid_replay_capture_warning"] == ""
    assert json.loads(payload["mid_replay_capture_roles_json"]) == ["wrist", "overhead"]
    assert set(mid_artifacts.keys()) == {"wrist", "overhead"}
    assert len(mid_artifacts["wrist"]) == 3
    assert len(mid_artifacts["overhead"]) == 3
    assert mid_artifacts["wrist"][0].endswith("captures/wrist/mid_replay_01.png")
    assert mid_artifacts["overhead"][0].endswith("captures/overhead/mid_replay_01.png")
    assert (tmp_path / "results" / "replay_wrapper_mid_camera_smoke" / "replay-mid-run" / "captures" / "mid_replay_01.png").exists()
    assert (tmp_path / "results" / "replay_wrapper_mid_camera_smoke" / "replay-mid-run" / "captures" / "mid_replay_02.png").exists()
    assert (tmp_path / "results" / "replay_wrapper_mid_camera_smoke" / "replay-mid-run" / "captures" / "mid_replay_03.png").exists()
    assert (tmp_path / "results" / "replay_wrapper_mid_camera_smoke" / "replay-mid-run" / "captures" / "wrist" / "mid_replay_01.png").exists()
    assert (tmp_path / "results" / "replay_wrapper_mid_camera_smoke" / "replay-mid-run" / "captures" / "overhead" / "mid_replay_01.png").exists()


def test_run_replay_experiment_records_fractional_mid_replay_artifacts(tmp_path, monkeypatch):
    class _FakeRobot:
        def get_observation(self):
            return {
                "shoulder_pan.pos": 1.0,
                "shoulder_lift.pos": -70.0,
                "elbow_flex.pos": 30.0,
                "wrist_flex.pos": 60.0,
                "wrist_roll.pos": 5.0,
                "gripper.pos": 35.0,
            }

    class _FakeExecutor:
        def __init__(self):
            self.robot = _FakeRobot()

        def disconnect(self):
            return None

    class _SequenceCamera:
        def __init__(self, role: str):
            self.role = role
            self.frame_index = 0

        def capture(self, out_path: str) -> str:
            image = Image.new("RGB", (40, 40), color=(255, 255, 255))
            fill = (0, 0, 255) if self.role == "wrist" else (0, 255, 0)
            if self.frame_index % 2 == 1:
                for x in range(10, 30):
                    for y in range(10, 30):
                        image.putpixel((x, y), fill)
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            image.save(out_path)
            self.frame_index += 1
            return out_path

        def diagnostics(self):
            return {"backend": "sequence", "camera_role": self.role}

    class _FakeClock:
        def __init__(self):
            self.now = 0.0

        def perf_counter(self):
            return self.now

        def sleep(self, seconds):
            self.now += max(seconds, 0.2)

    class _FakePopen:
        def __init__(self, *args, **kwargs):
            self.returncode = None
            self._stdout = "replay ok\n"
            self._stderr = ""

        def poll(self):
            if clock.now >= 6.0:
                self.returncode = 0
                return 0
            return None

        def communicate(self):
            self.returncode = 0
            return self._stdout, self._stderr

        def kill(self):
            self.returncode = -9

    clock = _FakeClock()
    fake_cameras = {"wrist": _SequenceCamera("wrist"), "overhead": _SequenceCamera("overhead")}
    monkeypatch.setattr(so101_lab_module, "_build_executor", lambda settings: _FakeExecutor())
    monkeypatch.setattr(
        so101_lab_module,
        "_build_camera",
        lambda settings, executor: fake_cameras[settings.camera_role],
    )
    monkeypatch.setattr(so101_lab_module.subprocess, "Popen", _FakePopen)
    monkeypatch.setattr(so101_lab_module.time, "perf_counter", clock.perf_counter)
    monkeypatch.setattr(so101_lab_module.time, "sleep", clock.sleep)

    config = SO101LabExperimentConfig(
        experiment_name="replay_wrapper_fractional_mid_camera_smoke",
        task_instruction="Check fractional mid replay capture wrapper metadata persistence.",
        mode="replay_episode",
        output_root=str(tmp_path / "results"),
        robot=SO101RobotSettings(
            backend="lerobot",
            enable_robot=True,
            robot_port="/dev/mock",
            robot_id="so101_follower",
            robot_type="so101_follower",
            skip_motor_check=True,
            max_relative_target=None,
        ),
        camera=SO101CameraSettings(enabled=True, backend="opencv", camera_index=0, camera_role="wrist", require_motion_detection=False),
        cameras=(
            SO101CameraSettings(enabled=True, backend="opencv", camera_index=0, camera_role="wrist", require_motion_detection=False),
            SO101CameraSettings(enabled=True, backend="opencv", camera_index=1, camera_role="overhead", require_motion_detection=False),
        ),
        primary_camera_role="wrist",
        replay=SO101ReplaySettings(
            enabled=True,
            dataset_repo_id="user/mock-dataset",
            episode_index=2,
            local_dataset_path=str(tmp_path / "dataset"),
            source="lerobot_replay",
            capture_before=True,
            capture_after=True,
            save_replay_stdout=True,
            save_replay_stderr=True,
            requires_gripper=False,
            arm_only=True,
            exclude_action_keys=("gripper.pos",),
            mid_replay_capture=SO101MidReplayCaptureSettings(
                enabled=True,
                count=5,
                timing="fractional_replay_time",
                fractions=(0.2, 0.4, 0.6, 0.78, 0.92),
                start_delay_s=3.0,
                capture_interval_s=0.5,
                max_candidates=30,
                timeout_s=40.0,
                roles=("wrist", "overhead"),
            ),
        ),
        steps=(),
    )

    summary = run_experiment(config, run_id="replay-fractional-mid-run")
    payload = json.loads(Path(summary.summary_path).read_text(encoding="utf-8"))
    mid_artifacts = json.loads(payload["mid_replay_artifacts_json"])

    assert summary.success is True
    assert payload["mid_replay_capture_enabled"] is True
    assert payload["mid_replay_capture_count"] == 5
    assert payload["mid_replay_capture_timing"] == "fractional_replay_time"
    assert json.loads(payload["mid_replay_capture_fractions_json"]) == [0.2, 0.4, 0.6, 0.78, 0.92]
    assert payload["mid_replay_capture_start_delay_s"] == 3.0
    assert payload["mid_replay_capture_max_candidates"] == 30
    assert payload["mid_replay_capture_candidate_count"] == 6
    assert payload["mid_replay_capture_interval_s"] == 0.5
    assert payload["mid_replay_capture_timeout_s"] == 40.0
    assert payload["mid_replay_capture_timed_out"] is False
    assert payload["mid_replay_capture_warning"] == ""
    assert json.loads(payload["mid_replay_capture_roles_json"]) == ["wrist", "overhead"]
    assert set(mid_artifacts.keys()) == {"wrist", "overhead"}
    assert len(mid_artifacts["wrist"]) == 5
    assert len(mid_artifacts["overhead"]) == 5
    assert mid_artifacts["wrist"][0].endswith("captures/wrist/mid_replay_01.png")
    assert mid_artifacts["overhead"][4].endswith("captures/overhead/mid_replay_05.png")
    for index in range(1, 6):
        assert (tmp_path / "results" / "replay_wrapper_fractional_mid_camera_smoke" / "replay-fractional-mid-run" / "captures" / f"mid_replay_{index:02d}.png").exists()
        assert (tmp_path / "results" / "replay_wrapper_fractional_mid_camera_smoke" / "replay-fractional-mid-run" / "captures" / "wrist" / f"mid_replay_{index:02d}.png").exists()
        assert (tmp_path / "results" / "replay_wrapper_fractional_mid_camera_smoke" / "replay-fractional-mid-run" / "captures" / "overhead" / f"mid_replay_{index:02d}.png").exists()


def test_fractional_mid_capture_helper_stops_when_process_exits(monkeypatch):
    class _FakeClock:
        def __init__(self):
            self.now = 0.0

        def perf_counter(self):
            return self.now

        def sleep(self, seconds):
            self.now += max(seconds, 0.5)

    class _FakePopen:
        def __init__(self, *args, **kwargs):
            self.returncode = None

        def poll(self):
            if clock.now >= 1.0:
                self.returncode = 0
                return 0
            return None

        def communicate(self):
            self.returncode = 0
            return "stdout", "stderr"

        def terminate(self):
            self.returncode = -15

        def kill(self):
            self.returncode = -9

    clock = _FakeClock()
    monkeypatch.setattr(so101_lab_module.subprocess, "Popen", _FakePopen)
    monkeypatch.setattr(so101_lab_module.time, "perf_counter", clock.perf_counter)
    monkeypatch.setattr(so101_lab_module.time, "sleep", clock.sleep)

    calls: list[int] = []

    def _capture(candidate_index: int, timestamp_sec: float) -> dict[str, str]:
        calls.append(candidate_index)
        return {"wrist": f"candidate-{candidate_index}-{timestamp_sec:.1f}"}

    return_code, stdout, stderr, duration_sec, records, timed_out, warning, candidate_count = (
        so101_lab_module._run_replay_subprocess_with_fractional_mid_captures(
            replay_command=["replay"],
            on_mid_capture=_capture,
            start_delay_s=0.0,
            capture_poll_interval_sec=0.5,
            max_candidates=30,
            timeout_s=10.0,
        )
    )

    assert return_code == 0
    assert stdout == "stdout"
    assert stderr == "stderr"
    assert timed_out is False
    assert warning == ""
    assert candidate_count == 2
    assert calls == [1, 2]
    assert len(records) == 2


def test_fractional_mid_capture_helper_stops_at_max_candidates(monkeypatch):
    class _FakeClock:
        def __init__(self):
            self.now = 0.0

        def perf_counter(self):
            return self.now

        def sleep(self, seconds):
            self.now += max(seconds, 0.5)

    class _FakePopen:
        def __init__(self, *args, **kwargs):
            self.returncode = None

        def poll(self):
            if clock.now >= 2.0:
                self.returncode = 0
                return 0
            return None

        def communicate(self):
            self.returncode = 0
            return "stdout", "stderr"

        def terminate(self):
            self.returncode = -15

        def kill(self):
            self.returncode = -9

    clock = _FakeClock()
    monkeypatch.setattr(so101_lab_module.subprocess, "Popen", _FakePopen)
    monkeypatch.setattr(so101_lab_module.time, "perf_counter", clock.perf_counter)
    monkeypatch.setattr(so101_lab_module.time, "sleep", clock.sleep)

    calls: list[int] = []

    def _capture(candidate_index: int, timestamp_sec: float) -> dict[str, str]:
        calls.append(candidate_index)
        return {"wrist": f"candidate-{candidate_index}-{timestamp_sec:.1f}"}

    _, _, _, _, records, timed_out, warning, candidate_count = so101_lab_module._run_replay_subprocess_with_fractional_mid_captures(
        replay_command=["replay"],
        on_mid_capture=_capture,
        start_delay_s=0.0,
        capture_poll_interval_sec=0.5,
        max_candidates=2,
        timeout_s=10.0,
    )

    assert timed_out is False
    assert candidate_count == 2
    assert calls == [1, 2]
    assert len(records) == 2
    assert "max_candidates=2" in warning


def test_fractional_mid_capture_helper_times_out_and_terminates_process(monkeypatch):
    class _FakeClock:
        def __init__(self):
            self.now = 0.0

        def perf_counter(self):
            return self.now

        def sleep(self, seconds):
            self.now += max(seconds, 0.5)

    class _FakePopen:
        def __init__(self, *args, **kwargs):
            self.returncode = None
            self.terminated = False

        def poll(self):
            return None

        def communicate(self):
            self.returncode = -15 if self.terminated else 0
            return "stdout", "stderr"

        def terminate(self):
            self.terminated = True
            self.returncode = -15

        def kill(self):
            self.returncode = -9

    clock = _FakeClock()
    fake_process = _FakePopen()
    monkeypatch.setattr(so101_lab_module.subprocess, "Popen", lambda *args, **kwargs: fake_process)
    monkeypatch.setattr(so101_lab_module.time, "perf_counter", clock.perf_counter)
    monkeypatch.setattr(so101_lab_module.time, "sleep", clock.sleep)

    def _capture(candidate_index: int, timestamp_sec: float) -> dict[str, str]:
        return {"wrist": f"candidate-{candidate_index}-{timestamp_sec:.1f}"}

    _, _, _, _, records, timed_out, warning, candidate_count = so101_lab_module._run_replay_subprocess_with_fractional_mid_captures(
        replay_command=["replay"],
        on_mid_capture=_capture,
        start_delay_s=0.0,
        capture_poll_interval_sec=0.5,
        max_candidates=30,
        timeout_s=1.0,
    )

    assert timed_out is True
    assert fake_process.terminated is True
    assert "timed out" in warning
    assert candidate_count >= 1
    assert len(records) >= 1


def test_run_experiment_with_gripper_actions_in_dryrun(tmp_path):
    config = SO101LabExperimentConfig(
        experiment_name="gripper_smoke",
        task_instruction="Check dry-run gripper flow.",
        output_root=str(tmp_path / "results"),
        robot=SO101RobotSettings(backend="dryrun", enable_robot=False),
        camera=SO101CameraSettings(enabled=False),
        steps=(
            SO101MotionStep(name="open", action="open_gripper", repeat=1, settle_time_sec=0.0),
            SO101MotionStep(name="close", action="close_gripper", repeat=1, settle_time_sec=0.0),
        ),
    )

    summary = run_experiment(config, run_id="gripper-run")

    with open(summary.csv_path, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert summary.success is True
    assert rows[0]["action"] == "open_gripper"
    assert rows[0]["command_target_value"] == "60.0"
    assert rows[1]["action"] == "close_gripper"
    assert rows[1]["command_target_value"] == "5.0"
    assert rows[0]["observation_before_json"] == ""
    assert rows[0]["observation_after_json"] == ""


def test_run_experiment_with_forward_scale_records_payload(tmp_path):
    config = SO101LabExperimentConfig(
        experiment_name="forward_scale_smoke",
        task_instruction="Check forward calibration metadata.",
        output_root=str(tmp_path / "results"),
        robot=SO101RobotSettings(backend="dryrun", enable_robot=False),
        camera=SO101CameraSettings(enabled=False),
        steps=(
            SO101MotionStep(name="forward_scaled", action="forward", repeat=1, settle_time_sec=0.0, command_scale=0.4),
        ),
    )

    summary = run_experiment(config, run_id="forward-scale-run")

    with open(summary.csv_path, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert summary.success is True
    assert '"command_scale": 0.4' in summary.forward_command_scales_json
    assert rows[0]["command_scale"] == "0.4"
    assert '"relative_deltas"' in rows[0]["command_payload_json"]


def test_run_experiment_records_object_metadata_in_summary(tmp_path):
    config = SO101LabExperimentConfig(
        experiment_name="object_metadata_smoke",
        task_instruction="Check object-present metadata persistence.",
        output_root=str(tmp_path / "results"),
        robot=SO101RobotSettings(backend="dryrun", enable_robot=False),
        camera=SO101CameraSettings(enabled=False),
        object=SO101ObjectSettings(
            present=True,
            description="small sponge block",
            placement_notes="centered between the gripper tips",
            operator_visual_check_required=True,
            operator_visual_check=True,
            operator_visual_notes="operator confirmed clearances before the run",
        ),
        steps=(SO101MotionStep(name="stop_once", action="stop", repeat=1, settle_time_sec=0.0, expect_motion=False),),
    )

    summary = run_experiment(config, run_id="object-meta-run")
    payload = json.loads(Path(summary.summary_path).read_text(encoding="utf-8"))

    assert summary.success is True
    assert payload["object_present"] is True
    assert payload["object_description"] == "small sponge block"
    assert payload["operator_visual_check_required"] is True
    assert payload["operator_visual_check"] is True
    assert "clearances" in payload["operator_visual_notes"]


def test_run_experiment_records_aggressive_approach_metadata(tmp_path):
    config = SO101LabExperimentConfig(
        experiment_name="aggressive_metadata_smoke",
        task_instruction="Check aggressive approach metadata persistence.",
        output_root=str(tmp_path / "results"),
        aggressive_approach_enabled=True,
        operator_reached_target=True,
        target_reached_notes="operator saw the gripper reach the object edge",
        robot=SO101RobotSettings(backend="dryrun", enable_robot=False),
        camera=SO101CameraSettings(enabled=False),
        object=SO101ObjectSettings(
            present=True,
            description="small sponge block",
            operator_visual_check_required=True,
            operator_visual_check=True,
        ),
        steps=(
            SO101MotionStep(name="approach_pregrasp_stage_1", action="forward", repeat=1, settle_time_sec=0.0, command_scale=0.7),
            SO101MotionStep(name="approach_pregrasp_stage_2", action="forward", repeat=1, settle_time_sec=0.0, command_scale=0.7),
            SO101MotionStep(name="approach_pregrasp_stage_3", action="forward", repeat=1, settle_time_sec=0.0, command_scale=0.7),
        ),
    )

    summary = run_experiment(config, run_id="aggressive-meta-run")
    payload = json.loads(Path(summary.summary_path).read_text(encoding="utf-8"))

    assert summary.success is True
    assert payload["aggressive_approach_enabled"] is True
    assert payload["approach_stage_count"] == 3
    assert '"step_name": "approach_pregrasp_stage_1"' in payload["approach_command_scales_json"]
    assert payload["operator_reached_target"] is True
    assert "reach the object edge" in payload["target_reached_notes"]


def test_config_round_trip_preserves_relative_deltas_and_max_relative_target(tmp_path):
    config = create_grasp_check_object_big_approach_experiment_config(output_root=tmp_path / "results")
    config_path = tmp_path / "big_approach.json"
    save_experiment_config(config_path, config)

    loaded = load_experiment_config(config_path)

    assert loaded.steps[2].relative_deltas == {
        "elbow_flex.pos": -6.0,
        "shoulder_lift.pos": 6.0,
        "wrist_flex.pos": 3.5,
    }
    assert loaded.steps[2].max_relative_target == 8.0


def test_run_experiment_records_requested_and_clamped_payloads(tmp_path):
    config = SO101LabExperimentConfig(
        experiment_name="payload_logging_smoke",
        task_instruction="Check requested/clamped payload logging.",
        output_root=str(tmp_path / "results"),
        robot=SO101RobotSettings(backend="dryrun", enable_robot=False),
        camera=SO101CameraSettings(enabled=False),
        steps=(
            SO101MotionStep(
                name="approach_pregrasp_big",
                action="forward",
                repeat=1,
                settle_time_sec=0.0,
                relative_deltas={"elbow_flex.pos": -6.0, "shoulder_lift.pos": 6.0, "wrist_flex.pos": 3.5},
                max_relative_target=8.0,
            ),
        ),
    )

    summary = run_experiment(config, run_id="payload-logging-run")
    with open(summary.csv_path, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert rows[0]["command_max_relative_target"] == "8.0"
    assert rows[0]["requested_relative_deltas_json"] != ""
    assert rows[0]["clamped_relative_deltas_json"] != ""
    assert rows[0]["command_payload_json"] != ""


def test_run_experiment_records_absolute_target_payloads(tmp_path):
    config = SO101LabExperimentConfig(
        experiment_name="absolute_payload_logging_smoke",
        task_instruction="Check absolute-target payload logging.",
        output_root=str(tmp_path / "results"),
        robot=SO101RobotSettings(backend="dryrun", enable_robot=False),
        camera=SO101CameraSettings(enabled=False),
        steps=(
            SO101MotionStep(
                name="reach_object_pose",
                action="reach_object_pose",
                repeat=1,
                settle_time_sec=0.0,
                absolute_targets={
                    "shoulder_pan.pos": 0.5,
                    "shoulder_lift.pos": -96.0,
                    "elbow_flex.pos": 92.0,
                    "wrist_flex.pos": 71.5,
                    "wrist_roll.pos": 3.5,
                    "gripper.pos": 32.0,
                },
                max_relative_target=70.0,
            ),
        ),
    )

    summary = run_experiment(config, run_id="absolute-payload-run")
    with open(summary.csv_path, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert summary.success is True
    assert rows[0]["requested_absolute_targets_json"] != ""
    assert rows[0]["clamped_absolute_targets_json"] != ""
    assert '"shoulder_lift.pos": -96.0' in rows[0]["command_payload_json"]


def test_run_experiment_camera_motion_detection_with_fake_camera(tmp_path, monkeypatch):
    class _SequenceCamera:
        def __init__(self):
            self.frame_index = 0

        def capture(self, out_path: str) -> str:
            image = Image.new("RGB", (48, 48), color=(255, 255, 255))
            if self.frame_index % 2 == 1:
                for x in range(12, 36):
                    for y in range(16, 32):
                        image.putpixel((x, y), (0, 0, 0))
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            image.save(out_path)
            self.frame_index += 1
            return out_path

    monkeypatch.setattr("lerobot.research.so101_lab._build_camera", lambda settings, executor: _SequenceCamera())
    config = SO101LabExperimentConfig(
        experiment_name="motion_detect",
        task_instruction="Check camera verification.",
        output_root=str(tmp_path / "results"),
        robot=SO101RobotSettings(backend="dryrun", enable_robot=False),
        camera=SO101CameraSettings(enabled=True, backend="dummy", motion_pixel_threshold=1.0, require_motion_detection=True),
        steps=(
            SO101MotionStep(name="forward_once", action="forward", repeat=1, settle_time_sec=0.0),
        ),
    )

    summary = run_experiment(config, run_id="motion-run")

    with open(summary.csv_path, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert summary.success is True
    assert summary.camera_motion_verified_steps == 1
    assert rows[0]["motion_detected"] in {"True", "true", "1"}
    assert rows[0]["motion_verification_passed"] in {"True", "true", "1"}
    assert rows[0]["estimated_pixel_displacement"] != ""
    assert rows[0]["motion_verification_reason"] != ""
    assert rows[0]["joint_motion_verification_reason"] != ""


def test_stop_step_fails_motion_verification_when_unexpected_motion_is_detected(tmp_path, monkeypatch):
    class _SequenceCamera:
        def __init__(self):
            self.frame_index = 0

        def capture(self, out_path: str) -> str:
            image = Image.new("RGB", (48, 48), color=(255, 255, 255))
            if self.frame_index % 2 == 1:
                for x in range(12, 36):
                    for y in range(16, 32):
                        image.putpixel((x, y), (0, 0, 0))
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            image.save(out_path)
            self.frame_index += 1
            return out_path

    monkeypatch.setattr("lerobot.research.so101_lab._build_camera", lambda settings, executor: _SequenceCamera())
    config = SO101LabExperimentConfig(
        experiment_name="unexpected_motion",
        task_instruction="Stop should not appear as motion.",
        output_root=str(tmp_path / "results"),
        robot=SO101RobotSettings(backend="dryrun", enable_robot=False),
        camera=SO101CameraSettings(enabled=True, backend="dummy", motion_pixel_threshold=1.0, require_motion_detection=True),
        steps=(
            SO101MotionStep(name="stop_once", action="stop", repeat=1, settle_time_sec=0.0, expect_motion=False),
        ),
    )

    summary = run_experiment(config, run_id="unexpected-stop")

    with open(summary.csv_path, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert summary.success is True
    assert summary.motion_verification_status == "warning"
    assert summary.overall_status == "warning"
    assert summary.camera_motion_unverified_steps == 1
    assert rows[0]["motion_verification_passed"] in {"False", "false", "0"}
    assert rows[0]["joint_motion_verification_passed"] == ""


def test_disconnect_error_is_reported_in_summary(tmp_path, monkeypatch):
    class _FakeExecutor:
        def execute(self, action: str) -> str:
            return f"executed:{action}"

        def disconnect(self):
            raise RuntimeError("disconnect failed")

    monkeypatch.setattr("lerobot.research.so101_lab._build_executor", lambda settings: _FakeExecutor())
    config = SO101LabExperimentConfig(
        experiment_name="disconnect_report",
        task_instruction="disconnect path",
        output_root=str(tmp_path / "results"),
        robot=SO101RobotSettings(backend="dryrun", enable_robot=False),
        camera=SO101CameraSettings(enabled=False),
        steps=(SO101MotionStep(name="stop_once", action="stop", repeat=1, settle_time_sec=0.0),),
    )

    summary = run_experiment(config, run_id="disconnect-run")

    assert summary.success is False
    assert "disconnect failed" in summary.disconnect_error
    assert Path(summary.summary_path).exists()
    assert summary.execution_phase_success is True
    assert summary.cleanup_success is False
    assert summary.overall_status == "error"


def test_baseline_metadata_json_is_valid():
    payload = json.loads(
        Path("configs/so101_lab/baselines/simple_arm_only_reach_135705.json").read_text(encoding="utf-8")
    )

    assert payload["baseline_id"] == "simple_arm_only_reach_135705"
    assert payload["status"] == "accepted"
    assert payload["dataset"]["repo_id"] == "k-uryu/so101-arm-only-reach-simple-20260618-135705"


def test_object_target_grasp_task_spec_json_is_valid():
    payload = json.loads(Path("configs/so101_lab/task_specs/object_target_grasp_v1.json").read_text(encoding="utf-8"))

    assert payload["task_type"] == "object_target_grasp"
    assert payload["goal"] == "grasp the specified target object and lift it slightly"
    assert payload["inputs"]["visual_observation"] == ["wrist", "overhead"]
    assert payload["inputs"]["robot_state"][-1] == "gripper.pos"
    assert payload["outputs"]["action"][-1] == "gripper.pos"
    assert "wrong_object_grasped" in payload["success_labels"]
    assert "target_selection_accuracy" in payload["evaluation_metrics"]


def test_so101_target_grasp_foundation_manifest_json_is_valid():
    payload = json.loads(
        Path("configs/so101_lab/training_manifests/so101_target_grasp_foundation_manifest_v1.json").read_text(encoding="utf-8")
    )

    assert payload["foundation_name"] == "SO101 Target-Conditioned Grasp Foundation v1"
    assert payload["main_task"] == "object_target_grasp"
    assert payload["baseline_policy_priority"][0] == "ACT"
    assert "bursomi/so101_grasp_dataset" in {item["dataset_id"] for item in payload["public_pretrain_datasets"]}
    assert "lerobot/svla_so101_pickplace" in {item["dataset_id"] for item in payload["public_pretrain_datasets"]}
    assert len(payload["canonical_action_schema"]) == 6
    assert payload["camera_schema"]["primary"] == "wrist"
    assert payload["camera_schema"]["secondary"] == "overhead"


def test_object_target_grasp_10demo_set_json_is_valid():
    payload = json.loads(
        Path("configs/so101_lab/baselines/object_target_grasp_v1_10demo_set.json").read_text(encoding="utf-8")
    )

    assert payload["set_id"] == "object_target_grasp_v1_10demo_set"
    assert payload["task_type"] == "object_target_grasp"
    assert payload["total_episodes"] == 10
    assert payload["adopted_usable_count"] == 10
    assert payload["target_balance"] == {"pen": 5, "white_box": 5}
    assert len(payload["included_runs"]) == 10
    assert len(payload["included_datasets"]) == 10
    assert payload["camera_setup"]["primary_camera_role"] == "wrist"
    assert payload["mid_replay_capture"]["timing"] == "fractional_replay_time"
    assert payload["target_condition_metadata_required"] is True
    assert payload["intended_use"][0] == "ACT baseline preparation"
    assert payload["not_intended_use"][-1] == "final benchmark claim by itself"


def test_object_target_grasp_10demo_manifest_json_is_valid():
    payload = json.loads(
        Path("configs/so101_lab/training_manifests/object_target_grasp_v1_10demo_manifest.json").read_text(encoding="utf-8")
    )

    assert payload["manifest_name"] == "object_target_grasp_v1_10demo_manifest"
    assert payload["task_type"] == "object_target_grasp"
    assert payload["policy_baseline"] == "ACT"
    assert "bursomi/so101_grasp_dataset" in {item["dataset_id"] for item in payload["public_pretraining_sources"]}
    assert "lerobot/svla_so101_pickplace" in {item["dataset_id"] for item in payload["public_pretraining_sources"]}
    assert payload["self_finetune_sources"][0]["set_id"] == "object_target_grasp_v1_10demo_set"
    assert payload["eval_sources"][0]["set_id"] == "object_target_grasp_v1_10demo_set"
    assert payload["quality_filter"]["required_visual_target_grasp_result"] == "target_lift_success"
    assert payload["train_val_split_recommendation"]["policy"] == "balanced_by_target_label"


def test_so101_lab_readme_links_physical_ai_goal():
    readme = Path("examples/research/so101_lab/README.md").read_text(encoding="utf-8")

    assert "PHYSICAL_AI_IMPLEMENTATION_GOAL.md" in readme
    assert "object_target_grasp" in readme
    assert "ACT" in readme
    assert "object_target_grasp_v1_10demo_set" in readme


def test_generate_so101_foundation_fit_audit_discovers_public_datasets_and_writes_tables(tmp_path):
    output_dir = tmp_path / "foundation_fit_audit"

    rows, csv_path, json_path, readme_path = generate_so101_foundation_fit_audit(output_dir=output_dir)

    assert csv_path.exists()
    assert json_path.exists()
    assert readme_path.exists()
    assert len(rows) == 8

    with csv_path.open(encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert set(csv_rows[0].keys()) == set(AUDIT_COLUMNS)

    json_rows = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(json_rows) == 8

    public_row = next(row for row in json_rows if row["dataset_id"] == "bursomi/so101_grasp_dataset")
    assert public_row["exists"] is True
    assert public_row["expected_role_in_foundation"] == "primary_motion_prior_pretrain"
    assert public_row["local_path"].endswith("results/public_so101_datasets/bursomi__so101_grasp_dataset")
    assert public_row["usable_for_public_pretrain"] == "true"
    assert public_row["has_language_instruction"] is True
    assert "lego block" in public_row["task_summary"]
    assert "motion prior" in public_row["main_limitations"].lower()

    svla_row = next(row for row in json_rows if row["dataset_id"] == "lerobot/svla_so101_pickplace")
    assert svla_row["exists"] is True
    assert svla_row["expected_role_in_foundation"] == "secondary_pickplace_reference"
    assert svla_row["local_path"].endswith("results/public_so101_datasets/lerobot__svla_so101_pickplace")
    assert svla_row["usable_for_public_pretrain"] in {"true", "partial"}
    assert svla_row["canonical_action_schema_match"] == "true"
    assert svla_row["camera_schema_match_to_self"] == "partial"
    assert "pink lego brick into the transparent box" in svla_row["task_summary"]

    self_row = next(row for row in json_rows if row["dataset_id"] == "simple_arm_only_reach_set_v1")
    assert self_row["exists"] is True
    assert self_row["usable_for_self_finetune"] == "weak"
    assert self_row["usable_for_object_target_grasp"] == "false"
    assert self_row["canonical_action_schema_match"] == "true"
    assert self_row["camera_schema_match_to_self"] == "false"

    grasp_row = next(row for row in json_rows if row["dataset_id"] == "object_place_minimal_trial_set_v1")
    assert grasp_row["usable_for_self_finetune"] == "partial"
    assert grasp_row["usable_for_object_target_grasp"] == "partial"
    assert grasp_row["expected_role_in_foundation"] == "self_robot_stability_and_environment_validation"

    readme = readme_path.read_text(encoding="utf-8")
    assert "public dataset は missing ではなく" in readme
    assert "bursomi/so101_grasp_dataset は primary motion prior" in readme
    assert "self object_target_grasp data collection" in readme


def test_generate_so101_foundation_fit_audit_keeps_missing_public_rows_missing(tmp_path):
    output_dir = tmp_path / "foundation_fit_audit_missing"
    empty_dataset_root = tmp_path / "empty_datasets"

    rows, _, json_path, _ = generate_so101_foundation_fit_audit(
        output_dir=output_dir,
        dataset_roots_root=empty_dataset_root,
    )

    json_rows = json.loads(json_path.read_text(encoding="utf-8"))
    public_row = next(row for row in json_rows if row["dataset_id"] == "bursomi/so101_grasp_dataset")
    assert public_row["exists"] is False
    assert public_row["usable_for_public_pretrain"] == "false"
    assert "missing" in public_row["notes"].lower()
    assert len(rows) == 8


def test_audit_so101_act_readiness_discovers_datasets_and_writes_tables(tmp_path):
    output_dir = tmp_path / "act_readiness_audit"

    rows, csv_path, json_path, readme_path = generate_so101_act_readiness_audit(output_dir=output_dir)

    assert Path("scripts/audit_so101_act_readiness.py").exists()
    assert ACT_READINESS_OUTPUT_DIR == Path("results/so101_lab/act_readiness_audit").resolve()
    assert csv_path.exists()
    assert json_path.exists()
    assert readme_path.exists()
    assert len(rows) == 9

    with csv_path.open(encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert set(csv_rows[0].keys()) == set(ACT_READINESS_COLUMNS)

    json_rows = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(json_rows) == 9

    public_row = next(row for row in json_rows if row["dataset_id"] == "bursomi/so101_grasp_dataset")
    assert public_row["exists"] is True
    assert public_row["expected_training_role"] == "public_motion_prior_pretrain"
    assert public_row["requires_action_mapping"] is True
    assert public_row["requires_target_condition_collection"] is True
    assert public_row["can_train_act_directly"] == "partial"

    svla_row = next(row for row in json_rows if row["dataset_id"] == "lerobot/svla_so101_pickplace")
    assert svla_row["exists"] is True
    assert svla_row["expected_training_role"] == "secondary_pickplace_pretrain_reference"
    assert svla_row["canonical_action_schema_match"] == "true"
    assert svla_row["requires_target_condition_collection"] is True
    assert svla_row["recommended_use_for_act"] == "secondary ACT pretraining/reference only"

    planned_row = next(row for row in json_rows if row["dataset_id"] == "object_target_grasp_v1")
    assert planned_row["exists"] is False
    assert planned_row["expected_training_role"] == "main_self_finetune_and_eval_data"
    assert planned_row["can_train_act_directly"] == "planned"
    assert planned_row["requires_target_condition_collection"] is True

    readme = readme_path.read_text(encoding="utf-8")
    assert "ACT baseline の意味" in readme
    assert "public dataset は ACT pretraining には有用" in readme
    assert "object_target_grasp_v1 data collection" in readme


def test_audit_so101_act_readiness_keeps_missing_public_rows_missing(tmp_path):
    output_dir = tmp_path / "act_readiness_audit_missing"
    empty_public_root = tmp_path / "empty_public_datasets"

    rows, _, json_path, _ = generate_so101_act_readiness_audit(
        output_dir=output_dir,
        public_dataset_root=empty_public_root,
    )

    json_rows = json.loads(json_path.read_text(encoding="utf-8"))
    public_row = next(row for row in json_rows if row["dataset_id"] == "bursomi/so101_grasp_dataset")
    assert public_row["exists"] is False
    assert public_row["can_train_act_directly"] == "false"
    assert "missing" in public_row["notes"].lower()
    assert len(rows) == 9


def test_audit_so101_act_dataset_prep_discovers_target_set_and_writes_tables(tmp_path):
    output_dir = tmp_path / "act_dataset_prep_audit"

    rows, csv_path, json_path, readme_path = generate_so101_act_dataset_prep_audit(output_dir=output_dir)

    assert Path("scripts/audit_so101_act_dataset_prep.py").exists()
    assert ACT_DATASET_PREP_OUTPUT_DIR == Path("results/so101_lab/act_dataset_prep_audit").resolve()
    assert csv_path.exists()
    assert json_path.exists()
    assert readme_path.exists()
    assert len(rows) == 10

    with csv_path.open(encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert set(csv_rows[0].keys()) == set(
        {
            "run_id",
            "dataset_repo_id",
            "dataset_root",
            "dataset_exists",
            "meta_exists",
            "data_exists",
            "episode_count",
            "fps",
            "robot_type",
            "task_type",
            "task_instruction",
            "target_label",
            "distractor_labels_json",
            "visual_target_grasp_result",
            "quality_note",
            "observation_state_key_exists",
            "action_key_exists",
            "camera_keys_json",
            "required_camera_keys_present",
            "action_dim",
            "state_dim",
            "act_ready_status",
            "blocking_issues_json",
            "warnings_json",
            "recommended_split",
        }
    )

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    summary = payload["summary"]
    audit_rows = payload["rows"]

    assert len(audit_rows) == 10
    assert summary["total_demos"] == 10
    assert summary["pen_count"] == 5
    assert summary["white_box_count"] == 5
    assert summary["target_lift_success_count"] == 10
    assert summary["release_drop_at_end_count"] == 2
    assert summary["train_count"] == 8
    assert summary["val_count"] == 2
    assert json.loads(summary["train_target_balance_json"]) == {"pen": 4, "white_box": 4}
    assert json.loads(summary["val_target_balance_json"]) == {"pen": 1, "white_box": 1}
    assert json.loads(summary["act_ready_status_counts_json"])["blocked"] == 0

    val_rows = [row for row in audit_rows if row["recommended_split"] == "val"]
    assert len(val_rows) == 2
    assert {row["target_label"] for row in val_rows} == {"pen", "white_box"}

    assert all(row["act_ready_status"] != "blocked" for row in audit_rows)
    assert all(row["visual_target_grasp_result"] == "target_lift_success" for row in audit_rows)
    assert all(row["dataset_exists"] is True for row in audit_rows)
    assert all(row["meta_exists"] is True for row in audit_rows)
    assert all(row["data_exists"] is True for row in audit_rows)
    assert all(row["required_camera_keys_present"] is True for row in audit_rows)
    assert all(row["action_key_exists"] is True for row in audit_rows)
    assert all(row["observation_state_key_exists"] is True for row in audit_rows)
    assert all(json.loads(row["camera_keys_json"]) == ["overhead", "wrist"] for row in audit_rows)

    target_row = next(row for row in audit_rows if row["run_id"] == "replay-object-target-grasp-eraser-172344-multicam-frac-safe-1")
    assert target_row["target_label"] == "white_box"
    assert json.loads(target_row["distractor_labels_json"]) == ["pen"]
    assert "eraser" in target_row["quality_note"]
    assert json.loads(target_row["warnings_json"])

    release_row = next(row for row in audit_rows if row["run_id"] == "replay-object-target-grasp-pen-174823-multicam-frac-safe-1")
    assert "release/drop" in release_row["quality_note"]
    assert json.loads(release_row["warnings_json"])

    readme = readme_path.read_text(encoding="utf-8")
    assert "act_dataset_prep_audit" in readme
    assert "dry-run" in readme
    assert "bursomi/so101_grasp_dataset" in readme
    assert "lerobot/svla_so101_pickplace" in readme

    manifest_payload = json.loads(
        Path("configs/so101_lab/training_manifests/object_target_grasp_v1_10demo_manifest.json").read_text(encoding="utf-8")
    )
    assert {item["dataset_id"] for item in payload["public_pretraining_sources"]} == {
        item["dataset_id"] for item in manifest_payload["public_pretraining_sources"]
    }
    assert payload["public_pretraining_sources"][0]["role"] == "primary_motion_prior_pretrain"


def test_act_smoke_train_config_and_plan_are_generated(tmp_path):
    config_path = Path("configs/so101_lab/training/act_object_target_grasp_v1_10demo_smoke.json")
    assert config_path.exists()

    config_payload = json.loads(config_path.read_text(encoding="utf-8"))
    assert config_payload["policy_type"] == "ACT"
    assert config_payload["mode"] == "smoke_train"
    assert config_payload["is_full_training"] is False
    assert config_payload["train_count"] == 8
    assert config_payload["val_count"] == 2
    assert config_payload["recommended_num_steps"] <= 10
    assert config_payload["recommended_batch_size"] == 2
    assert config_payload["train_cli_entrypoint"] == "lerobot-train"
    assert Path(config_payload["train_cli_help_path"]).exists()
    assert config_payload["train_cli_help_path"].endswith("lerobot_train_help_direct_venv.txt")
    assert config_payload["command_status"] == "likely_candidate"
    assert config_payload["next_required_step"] == "record_smoke_result"
    assert "smoke_command_candidates" in config_payload

    output_dir = tmp_path / "act_smoke_train"
    plan, json_path, md_path, readme_path = generate_so101_act_smoke_train_plan(output_dir=output_dir)

    assert ACT_SMOKE_OUTPUT_DIR == Path("results/so101_lab/act_smoke_train").resolve()
    assert json_path.exists()
    assert md_path.exists()
    assert readme_path.exists()

    plan_payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert plan_payload["plan_name"] == "object_target_grasp_v1_10demo_act_smoke_plan"
    assert plan_payload["config_path"].endswith("act_object_target_grasp_v1_10demo_smoke.json")
    assert plan_payload["dataset_set_name"] == "object_target_grasp_v1_10demo_set"
    assert plan_payload["policy_type"] == "ACT"
    assert plan_payload["train_cli_entrypoint"] == "lerobot-train"
    assert plan_payload["train_cli_help_path"].endswith("lerobot_train_help_direct_venv.txt")
    assert plan_payload["command_status"] == "likely_candidate"
    assert plan_payload["readiness_summary"]["train_count"] == 8
    assert plan_payload["readiness_summary"]["val_count"] == 2
    assert plan_payload["not_full_training_statement"]
    assert len(plan_payload["smoke_command_candidates"]) == 2
    assert "./.venv/bin/lerobot-train" in plan_payload["smoke_command_candidates"][0]["command"]
    assert "k-uryu/so101-object-target-grasp-v1-10demo-merged" in plan_payload["smoke_command_candidates"][0]["command"]
    assert "results/lerobot_datasets/so101-object-target-grasp-v1-10demo-merged" in plan_payload["smoke_command_candidates"][0]["command"]
    assert "--dataset.episodes" not in plan_payload["smoke_command_candidates"][0]["command"]
    assert "'--dataset.episodes=[0,1,2,3,4,5,6,7,8,9]'" in plan_payload["smoke_command_candidates"][1]["command"]
    assert plan_payload["smoke_command_candidates"][0]["candidate"] is True
    assert plan_payload["smoke_command_candidates"][1]["candidate"] is False
    assert "primary" in plan_payload["smoke_command_candidates"][0]["notes"].lower()
    assert "optional" in plan_payload["smoke_command_candidates"][1]["notes"].lower()
    assert "--policy.push_to_hub=false" in plan_payload["smoke_command_candidates"][0]["command"]
    assert "--steps=10" in plan_payload["smoke_command_candidates"][0]["command"]
    assert "--batch_size=2" in plan_payload["smoke_command_candidates"][0]["command"]
    assert "--output_dir=results/so101_lab/act_smoke_train/object_target_grasp_v1_10demo_act_smoke_run" in plan_payload["smoke_command_candidates"][0]["command"]
    assert "--save_freq=10" in plan_payload["smoke_command_candidates"][0]["command"]
    assert "--wandb.enable=false" in plan_payload["smoke_command_candidates"][0]["command"]
    assert "--dataset.episodes" not in plan_payload["smoke_command_candidates"][0]["command"]
    assert "--policy.push_to_hub=false" in plan_payload["smoke_command_candidates"][1]["command"]
    assert "--steps=10" in plan_payload["smoke_command_candidates"][1]["command"]
    assert "--wandb.enable=false" in plan_payload["smoke_command_candidates"][1]["command"]

    assert len(plan_payload["train_runs"]) == 8
    assert len(plan_payload["val_runs"]) == 2
    assert plan_payload["target_balance_summary"]["overall"] == {"pen": 5, "white_box": 5}
    assert plan_payload["target_balance_summary"]["train"] == {"pen": 4, "white_box": 4}
    assert plan_payload["target_balance_summary"]["val"] == {"pen": 1, "white_box": 1}
    assert plan_payload["mapping_summary"]["observation_mapping"]["observation.state"] == "observation.state"
    assert plan_payload["mapping_summary"]["action_mapping"]["action"] == "action"
    assert plan_payload["mapping_summary"]["camera_mapping"]["wrist"] == "wrapper_artifact_only"
    assert "target_condition_enabled" in plan_payload["mapping_summary"]["target_condition_keys"]
    assert "confirmed_options_json" in plan_payload
    assert "uncertain_options_json" in plan_payload
    assert "missing_requirements_json" in plan_payload
    assert plan_payload["confirmed_options_json"]["policy"] == ["policy.repo_id", "policy.push_to_hub"]
    assert plan_payload["confirmed_options_json"]["training"] == ["steps", "batch_size", "output_dir", "save_freq"]
    assert plan_payload["confirmed_options_json"]["logging"] == ["wandb.enable"]
    assert "dataset.episodes exact serialization" in plan_payload["uncertain_options_json"]["dataset"]
    assert plan_payload["missing_requirements_json"] == []
    assert plan_payload["next_required_step"] == "record_smoke_result"

    readme = readme_path.read_text(encoding="utf-8")
    assert "ACT smoke train plan" in readme
    assert "full training ではありません" in readme
    assert "command_status" in readme
    assert "train_cli_help_path" in readme
    assert "zsh では" in readme

    md_text = md_path.read_text(encoding="utf-8")
    assert "primary" in md_text.lower()
    assert "optional" in md_text.lower()
    assert "manual checks" in md_text.lower()

    result_json = Path("results/so101_lab/act_smoke_train/object_target_grasp_v1_10demo_act_smoke_result.json")
    result_md = Path("results/so101_lab/act_smoke_train/object_target_grasp_v1_10demo_act_smoke_result.md")
    assert result_json.exists()
    assert result_md.exists()
    result_payload = json.loads(result_json.read_text(encoding="utf-8"))
    assert result_payload["status"] == "success"
    assert result_payload["completed_steps"] == 10
    assert result_payload["dataset_num_frames"] == 6600
    assert result_payload["dataset_num_episodes"] == 10
    assert result_payload["effective_batch_size"] == 2
    assert result_payload["num_learnable_params"] == 40171718
    assert result_payload["checkpoint_path"].endswith("model.safetensors")
    assert result_payload["hub_push"] is False
    assert result_payload["wandb"] is False


def test_act_200step_checkpoint_record_and_check_script_are_generated():
    config_path = Path("configs/so101_lab/training/act_object_target_grasp_v1_10demo_200step.json")
    result_json = Path("results/so101_lab/act_train/object_target_grasp_v1_10demo_act_200step_result.json")
    result_md = Path("results/so101_lab/act_train/object_target_grasp_v1_10demo_act_200step_result.md")
    act_train_readme = Path("results/so101_lab/act_train/README.md")
    server_training_readme = Path("results/so101_lab/server_training/README.md")
    check_script = Path("scripts/check_so101_act_policy_checkpoint.py")

    assert config_path.exists()
    assert check_script.exists()
    assert result_json.exists()
    assert result_md.exists()
    assert act_train_readme.exists()
    assert server_training_readme.exists()

    config_payload = json.loads(config_path.read_text(encoding="utf-8"))
    result_payload = json.loads(result_json.read_text(encoding="utf-8"))
    readme_text = Path("examples/research/so101_lab/README.md").read_text(encoding="utf-8")

    assert config_payload["status"] == "success"
    assert config_payload["completed_steps"] == 200
    assert config_payload["batch_size"] == 8
    assert config_payload["hub_push"] is False
    assert "--policy.push_to_hub=false" in config_payload["command"]

    assert result_payload["status"] == "success"
    assert result_payload["completed_steps"] == 200
    assert result_payload["batch_size"] == 8
    assert result_payload["effective_batch_size"] == 8
    assert result_payload["dataset_num_frames"] == 6600
    assert result_payload["dataset_num_episodes"] == 10
    assert result_payload["num_learnable_params"] == 40171718
    assert result_payload["hub_push"] is False
    assert result_payload["wandb"] is False
    assert result_payload["training_host"] == "cicero"
    assert result_payload["training_device"] == "cuda"
    assert result_payload["mac_checkpoint_returned"] is True
    assert result_payload["mac_policy_load_status"] == "success"
    assert result_payload["mac_dummy_inference_status"] == "success"
    assert result_payload["dummy_action_shape"] == [1, 6]
    assert result_payload["loaded_policy_class"] == "ACTPolicy"
    assert result_payload["input_features"] == ["observation.state", "observation.environment_state"]
    assert result_payload["output_features"] == ["action"]
    assert result_payload["checkpoint_200_path"].endswith("000200/pretrained_model/model.safetensors")
    assert result_payload["checkpoint_100_path"].endswith("000100/pretrained_model/model.safetensors")
    assert Path(result_payload["checkpoint_200_path"]).exists()
    assert Path(result_payload["checkpoint_100_path"]).exists()

    assert "ACTPolicy.from_pretrained" in result_md.read_text(encoding="utf-8")
    assert "checkpoint_200_path" in act_train_readme.read_text(encoding="utf-8")
    assert "Mac policy load" in server_training_readme.read_text(encoding="utf-8")
    assert "ACT 200 step checkpoint validation" in readme_text


def test_rollout_observation_adapter_and_safety_rollout_config_are_ready():
    raw_tensor_obs = {"observation.state": torch.arange(6, dtype=torch.float32)}
    adapted_tensor_obs = ensure_observation_environment_state(raw_tensor_obs)
    existing_tensor_obs = {
        "observation.state": torch.arange(6, dtype=torch.float32),
        "observation.environment_state": torch.ones(6, dtype=torch.float32),
    }
    preserved_tensor_obs = ensure_observation_environment_state(existing_tensor_obs)
    report = rollout_adapter_report(
        raw_tensor_obs,
        ["observation.state", "observation.environment_state", "action"],
    )

    config_path = Path("configs/so101_lab/rollout/act_object_target_grasp_v1_10demo_200step_safety_rollout.json")
    check_script = Path("scripts/check_so101_act_rollout_observation_adapter.py")
    rollout_script = Path("scripts/run_so101_act_policy_safety_rollout.py")
    rollout_readme = Path("results/so101_lab/rollouts/README.md")
    config_payload = json.loads(config_path.read_text(encoding="utf-8"))

    assert torch.is_tensor(adapted_tensor_obs["observation.environment_state"])
    assert torch.equal(adapted_tensor_obs["observation.environment_state"], raw_tensor_obs["observation.state"])
    assert torch.is_tensor(preserved_tensor_obs["observation.environment_state"])
    assert torch.equal(preserved_tensor_obs["observation.environment_state"], existing_tensor_obs["observation.environment_state"])
    assert torch.equal(preserved_tensor_obs["observation.state"], existing_tensor_obs["observation.state"])
    assert report["added_environment_state"] is True
    assert report["has_state"] is True
    assert report["has_environment_state"] is True
    assert report["missing_keys"] == ["action"]

    assert config_path.exists()
    assert check_script.exists()
    assert rollout_script.exists()
    assert rollout_readme.exists()
    assert config_payload["checkpoint_path"].endswith("000200/pretrained_model")
    assert config_payload["policy"]["type"] == "act"
    assert config_payload["policy"]["input_features"] == [
        "observation.state",
        "observation.environment_state",
    ]
    assert config_payload["policy"]["output_features"] == ["action"]
    assert config_payload["rollout"]["strategy"]["type"] == "sentry"
    assert config_payload["rollout"]["dataset"]["repo_id"].startswith("rollout_")
    assert config_payload["rollout"]["dataset"]["episode_time_s"] == 10
    assert config_payload["rollout"]["dataset"]["num_episodes"] == 1
    assert config_payload["rollout"]["dataset"]["fps"] == 10
    assert config_payload["rollout"]["dataset"]["push_to_hub"] is False
    assert "<TIMESTAMP>" in config_payload["rollout"]["dataset"]["root"]

    resolved_payload = build_so101_act_policy_safety_rollout_payload(
        config_path=config_path,
        timestamp="20260622_120000",
    )
    assert resolved_payload["resolved_dataset_root"].endswith("_20260622_120000")
    assert resolved_payload["resolved_dataset_repo_id"] == "k-uryu/rollout_so101_object_target_grasp_v1_10demo_act_200step_safety"
    assert resolved_payload["rollout"]["dataset"]["root"].endswith("_20260622_120000")
    assert resolved_payload["rollout"]["dataset"]["repo_id"] == "k-uryu/rollout_so101_object_target_grasp_v1_10demo_act_200step_safety"
    assert resolved_payload["rollout"]["dataset"]["push_to_hub"] is False
    assert resolved_payload["command_argv"][0] == "./.venv/bin/lerobot-rollout"
    assert "--policy.type=act" in resolved_payload["command_argv"]
    assert "--policy.pretrained_path=results/so101_lab/act_train/object_target_grasp_v1_10demo_act_200step_run/checkpoints/000200/pretrained_model" in resolved_payload["command_argv"]
    assert any(arg.startswith("--policy.input_features=") and "observation.environment_state" in arg for arg in resolved_payload["command_argv"])
    assert any(arg.startswith("--policy.output_features=") and "action" in arg for arg in resolved_payload["command_argv"])
    assert "--robot.id=so101_follower" in resolved_payload["command_argv"]
    assert "--strategy.type=sentry" in resolved_payload["command_argv"]
    assert "--dataset.repo_id=k-uryu/rollout_so101_object_target_grasp_v1_10demo_act_200step_safety" in resolved_payload["command_argv"]
    assert "--dataset.episode_time_s=10" in resolved_payload["command_argv"]
    assert "--dataset.num_episodes=1" in resolved_payload["command_argv"]
    assert "--dataset.push_to_hub=false" in resolved_payload["command_argv"]
    assert "--fps=10" in resolved_payload["command_argv"]
    assert "--dataset.root=" in resolved_payload["command_candidate"]
    assert "_20260622_120000" in resolved_payload["command_candidate"]
    assert "--policy.type=act" in resolved_payload["command_candidate"]
    assert "--policy.pretrained_path=results/so101_lab/act_train/object_target_grasp_v1_10demo_act_200step_run/checkpoints/000200/pretrained_model" in resolved_payload["command_candidate"]
    assert "--robot.id=so101_follower" in resolved_payload["command_candidate"]
    assert "--dataset.repo_id=k-uryu/rollout_so101_object_target_grasp_v1_10demo_act_200step_safety" in resolved_payload["command_candidate"]
    assert "--dataset.episode_time_s=10" in resolved_payload["command_candidate"]
    assert "--dataset.push_to_hub=false" in resolved_payload["command_candidate"]


def test_sentry_episode_duration_prefers_dataset_episode_time():
    dataset_cfg = DatasetRecordConfig(episode_time_s=10)
    dataset_features = {"camera": {"dtype": "video", "shape": (64, 64, 3)}}

    resolved_duration = resolve_episode_duration_seconds(
        dataset_cfg,
        dataset_features,
        10,
    )

    assert resolved_duration == 10.0


def test_timestamped_dataset_root_helper_appends_or_replaces_timestamp():
    templated_root = build_timestamped_dataset_root(
        "results/so101_lab/rollouts/rollout_so101_object_target_grasp_v1_10demo_act_200step_safety_<TIMESTAMP>",
        timestamp="20260622_120000",
    )

    appended_root = build_timestamped_dataset_root(
        "results/so101_lab/rollouts/rollout_so101_object_target_grasp_v1_10demo_act_200step_safety",
        timestamp="20260622_120000",
    )

    assert str(templated_root).endswith("_20260622_120000")
    assert str(appended_root).endswith("_20260622_120000")


def test_sentry_stop_condition_and_push_gating_helpers():
    stop_dataset = DatasetRecordConfig(num_episodes=1, push_to_hub=False)
    multi_dataset = DatasetRecordConfig(num_episodes=4, push_to_hub=True)
    unbounded_dataset = DatasetRecordConfig(num_episodes=0, push_to_hub=True)

    assert resolve_sentry_max_saved_episodes(stop_dataset) == 1
    assert resolve_sentry_max_saved_episodes(multi_dataset) == 4
    assert resolve_sentry_max_saved_episodes(unbounded_dataset) is None
    assert should_submit_sentry_background_push(
        push_to_hub=False,
        upload_every_n_episodes=5,
        episodes_since_push=5,
    ) is False
    assert should_submit_sentry_background_push(
        push_to_hub=True,
        upload_every_n_episodes=5,
        episodes_since_push=4,
    ) is False
    assert should_submit_sentry_background_push(
        push_to_hub=True,
        upload_every_n_episodes=5,
        episodes_since_push=5,
    ) is True


def test_vlm_scene_observer_config_prompt_parser_validator_and_capture(tmp_path):
    config_path = Path("configs/so101_lab/vlm/scene_observer_v1.json")
    readme_path = Path("results/so101_lab/vlm/README.md")

    assert config_path.exists()
    assert readme_path.exists()

    prompt = build_vlm_scene_prompt("Grasp the pen.", target_name="pen")
    white_box_prompt = build_vlm_scene_prompt("Grasp the white box.", target_name="white_box")
    parsed = parse_vlm_scene_response(
        '{"target_name":"pen","target_visible":true,"target_location":"front center","distractors":["white_box"],"confidence":0.82,"recommended_action":"approach target from above","risk_notes":["target is close to distractor"],"wrist_motor_block_visible":true,"wrist_motor_block_confidence":0.76,"wrist_motor_relative_position":"aligned_horizontally","wrist_motor_distance_band":"approaching","pregrasp_ready":false,"stop_recommended":false,"reobserve_recommended":false,"risk":"low","wrist_motor_reason":"The wrist motor block is visible and still approaching the target.","wrist_motor_over_target_band":false,"wrist_motor_centered_on_target_band":false,"wrist_motor_before_target_band":true,"wrist_motor_past_target_band":false,"target_band_occluded_by_robot":"partial","gripper_tip_relation_to_target_band":"before","pregrasp_ready_rule_candidate":false,"pregrasp_rule_reason":"The wrist motor block has not yet moved sufficiently over the target band."}'
    )
    validation = validate_vlm_scene_observation(parsed)
    missing_validation = validate_vlm_scene_observation({"target_name": "pen", "target_visible": True, "confidence": 0.5})

    assert "Grasp the pen." in prompt
    assert "Target name: pen" in prompt
    assert 'The JSON field "target_name" is not a free-form visual label.' in prompt
    assert 'Always output exactly: "target_name": "pen"' in prompt
    assert "wrist_motor_block_visible" in prompt
    assert "wrist_motor_relative_position" in prompt
    assert 'wrist_motor_distance_band: ["far", "approaching", "near_target_frontier", "pregrasp_band", "too_close", "unknown"]' in prompt
    assert "wrist_motor_over_target_band" in prompt
    assert "wrist_motor_centered_on_target_band" in prompt
    assert "wrist_motor_before_target_band" in prompt
    assert "wrist_motor_past_target_band" in prompt
    assert 'target_band_occluded_by_robot: ["none", "partial", "heavy", "unknown"]' in prompt
    assert 'gripper_tip_relation_to_target_band: ["before", "at_band", "past", "unknown"]' in prompt
    assert "pregrasp_ready_rule_candidate" in prompt
    assert "pregrasp_rule_reason" in prompt
    assert "For wrist_motor_over_target_band, do not require a strict full overlap." in prompt
    assert (
        "Mark it true when the wrist motor block is sufficiently close to the front edge through the upper area of the target band"
        in prompt
    )
    assert "For wrist_motor_before_target_band, only mark true when the wrist motor block is clearly still far enough away" in prompt
    assert "For gripper_tip_relation_to_target_band, use at_band when the gripper tip is near the front edge of the target band" in prompt
    assert "do not keep labeling that situation as before." in prompt
    assert 'If the wrist motor block is not visible or cannot be judged, output exactly:' in prompt
    assert (
        "In this setup, the best pre-grasp state is when the wrist motor block has moved sufficiently "
        "over the white target band, not merely when it first touches the band."
    ) in prompt
    assert "Do not mark early overlap as pregrasp_band if the gripper still needs to move forward." in prompt
    assert "Use near_target_frontier for early approach near the target." in prompt
    assert "Use pregrasp_band for the final forward-stop point before grasp preparation." in prompt
    assert "Judge each image independently and do not copy example values." in prompt
    assert "- step2 is typically approaching or near_target_frontier" in prompt
    assert "- step3 is typically near_target_frontier" in prompt
    assert "- step4 is the positive example of pregrasp_band" in prompt
    assert "- step4 is not too_close in this setup" in prompt
    assert 'The JSON field "target_name" is not a free-form visual label.' in white_box_prompt
    assert 'Always output exactly: "target_name": "white_box"' in white_box_prompt
    assert 'Even if a person or hand is visible, do not set target_name to the person.' in white_box_prompt
    assert parsed["target_name"] == "pen"
    assert validation["valid"] is True
    assert validation["confidence_in_range"] is True
    assert validation["target_visible_is_bool"] is True
    assert validation["wrist_motor_block_visible_is_bool"] is True
    assert validation["wrist_motor_block_confidence_in_range"] is True
    assert missing_validation["missing_keys"]

    none_image = validate_scene_image_path(None)
    missing_image = validate_scene_image_path(tmp_path / "missing_scene.jpg")
    unsupported_path = tmp_path / "scene.txt"
    unsupported_path.write_text("not an image", encoding="utf-8")
    unsupported_image = validate_scene_image_path(unsupported_path)
    valid_image_path = tmp_path / "scene_pen_front.jpg"
    valid_image_path.write_bytes(b"\xff\xd8\xff\xd9")
    valid_image = validate_scene_image_path(valid_image_path)

    assert none_image["image_provided"] is False
    assert missing_image["image_valid"] is False
    assert unsupported_image["image_valid"] is False
    assert valid_image["image_valid"] is True

    output_dir = tmp_path / "vlm"
    exit_code = run_capture_so101_vlm_scene_observation(
        [
            "--task_instruction",
            "Grasp the pen.",
            "--target_name",
            "pen",
            "--image_path",
            str(valid_image_path),
            "--output_dir",
            str(output_dir),
        ]
    )
    output_files = list(output_dir.glob("scene_observation_*/scene_observation.json"))
    assert exit_code == 0
    assert output_files
    capture_payload = json.loads(output_files[0].read_text(encoding="utf-8"))
    assert capture_payload["status"] == "success"
    assert capture_payload["image"]["image_valid"] is True
    assert capture_payload["image"]["image_path"].endswith("scene_pen_front.jpg")
    assert capture_payload["vlm_scene_observation"]["target_name"] == "pen"
    assert "wrist_motor_block_visible" in capture_payload["vlm_scene_observation"]
    assert capture_payload["vlm_scene_observation"]["wrist_motor_relative_position"] == "unknown"
    assert capture_payload["vlm_scene_observation"]["wrist_motor_distance_band"] == "approaching"
    assert capture_payload["vlm_scene_observation"]["wrist_motor_over_target_band"] is False
    assert capture_payload["vlm_scene_observation"]["target_band_occluded_by_robot"] == "partial"
    assert capture_payload["vlm_scene_observation"]["gripper_tip_relation_to_target_band"] == "before"
    assert capture_payload["vlm_scene_observation"]["pregrasp_ready_rule_candidate"] is False
    assert capture_payload["validation"]["confidence_in_range"] is True
    assert capture_payload["validation"]["target_visible_is_bool"] is True
    assert capture_payload["validation"]["wrist_motor_block_visible_is_bool"] is True
    assert capture_payload["validation"]["wrist_motor_block_confidence_in_range"] is True

    config_payload = json.loads(config_path.read_text(encoding="utf-8"))
    assert "image_path" in config_payload["notes"]


def test_wrist_motor_block_fields_fallback_to_safe_defaults():
    normalized = ensure_wrist_motor_block_observation_fields({"target_name": "white_box"})

    assert normalized["wrist_motor_block_visible"] is False
    assert normalized["wrist_motor_block_confidence"] == 0.0
    assert normalized["wrist_motor_relative_position"] == "unknown"
    assert normalized["wrist_motor_distance_band"] == "unknown"
    assert normalized["pregrasp_ready"] is False
    assert normalized["stop_recommended"] is False
    assert normalized["reobserve_recommended"] is False
    assert normalized["risk"] == "unknown"
    assert normalized["wrist_motor_reason"] == ""
    assert normalized["wrist_motor_over_target_band"] is False
    assert normalized["wrist_motor_centered_on_target_band"] is False
    assert normalized["wrist_motor_before_target_band"] is False
    assert normalized["wrist_motor_past_target_band"] is False
    assert normalized["target_band_occluded_by_robot"] == "unknown"
    assert normalized["gripper_tip_relation_to_target_band"] == "unknown"
    assert normalized["pregrasp_ready_rule_candidate"] is False
    assert normalized["pregrasp_rule_reason"] == ""


def test_wrist_motor_rule_candidate_is_derived_from_observation_facts():
    normalized = ensure_wrist_motor_block_observation_fields(
        {
            "wrist_motor_over_target_band": True,
            "wrist_motor_centered_on_target_band": True,
            "wrist_motor_past_target_band": False,
            "target_band_occluded_by_robot": "partial",
            "gripper_tip_relation_to_target_band": "at_band",
        }
    )

    assert normalized["pregrasp_ready_rule_candidate"] is True
    assert "Rule candidate is true" in normalized["pregrasp_rule_reason"]


def test_capture_task_scene_camera_config_resolution_and_help():
    config_path = Path("results/camera_config.json")
    parser = build_capture_task_scene_parser()
    readme_text = Path("results/so101_lab/vlm/README.md").read_text(encoding="utf-8")

    assert Path("scripts/capture_task_scene.py").exists()
    assert config_path.exists()
    assert resolve_camera_index(None, "overhead", str(config_path)) == 1
    assert "--camera-config" in parser.format_help()
    assert "capture_task_scene.py" in readme_text
    assert "capture_so101_vlm_scene_observation.py" in readme_text
    assert "--camera-role overhead --camera-config results/camera_config.json" in readme_text


def test_camera_profile_can_be_loaded_and_geometry_camera_is_top():
    profile_payload = so101_vlm_primitive_motion_module._resolve_camera_profile_payload(
        camera_profile="default_multiview",
        camera_profiles_path="configs/so101_lab/vlm_primitive/camera_profiles.json",
        camera_role="overhead",
        camera_index=None,
        geometry_camera="top",
    )

    assert profile_payload["camera_profile"] == "default_multiview"
    assert profile_payload["geometry_camera"] == "top"
    assert profile_payload["enabled_camera_roles"] == ["top", "hand", "side"]


def test_vla_receiver_camera_profile_can_be_loaded():
    profile_payload = so101_vlm_primitive_motion_module._resolve_camera_profile_payload(
        camera_profile="default_multiview_vla_receiver",
        camera_profiles_path="configs/so101_lab/vlm_primitive/camera_profiles.json",
        camera_role="overhead",
        camera_index=None,
        geometry_camera="top",
    )

    assert profile_payload["camera_profile"] == "default_multiview_vla_receiver"
    assert profile_payload["geometry_camera"] == "top"
    assert profile_payload["cameras"]["top"]["source_type"] == "vla_receiver"
    assert profile_payload["cameras"]["hand"]["source_type"] == "vla_receiver"
    assert profile_payload["cameras"]["side"]["source_type"] == "vla_receiver"


def test_vla_receiver_source_entry_builds_receiver_camera(monkeypatch):
    captured = {}

    class FakeReceiver:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(robot_real_module, "VLAReceiverCameraCapture", FakeReceiver)

    camera = robot_real_module.build_camera_from_source_entry(
        {
            "source_type": "vla_receiver",
            "server_address": "192.168.0.10",
            "port": 5560,
            "camera_name": "overhead",
            "timeout_ms": 3210,
            "warmup_s": 2,
        },
        route_backend="opencv",
        camera_role="top",
    )

    assert isinstance(camera, FakeReceiver)
    assert captured == {
        "server_address": "192.168.0.10",
        "port": 5560,
        "camera_name": "overhead",
        "camera_role": "top",
        "timeout_ms": 3210,
        "warmup_s": 2,
    }


def test_camera_profile_prefers_camera_dict_key_as_internal_role(tmp_path):
    profile_path = tmp_path / "camera_profiles.json"
    profile_path.write_text(
        json.dumps(
            {
                "overhead_only_vla_receiver": {
                    "geometry_camera": "top",
                    "cameras": {
                        "top": {
                            "source_type": "vla_receiver",
                            "server_address": "192.168.11.3",
                            "port": 5562,
                            "role": "overhead",
                            "remote_role": "overhead",
                            "enabled": True,
                            "save_frames": True,
                            "use_for_geometry": True,
                            "use_for_vlm_candidate_selection": True,
                        }
                    },
                }
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    profile_payload = so101_vlm_primitive_motion_module._resolve_camera_profile_payload(
        camera_profile="overhead_only_vla_receiver",
        camera_profiles_path=profile_path,
        camera_role="overhead",
        camera_index=None,
        geometry_camera="top",
    )

    assert profile_payload["enabled_camera_roles"] == ["top"]
    assert profile_payload["geometry_camera"] == "top"
    assert profile_payload["cameras"]["top"]["internal_role"] == "top"
    assert profile_payload["cameras"]["top"]["remote_role"] == "overhead"


def test_vlm_pasaana_phase_three_config_and_connection_script():
    config_path = Path("configs/so101_lab/vlm/pasaana_scene_observer_v1.json")
    check_script = Path("scripts/check_so101_vlm_pasaana_connection.py")
    config_payload = json.loads(config_path.read_text(encoding="utf-8"))

    assert config_path.exists()
    assert check_script.exists()
    assert config_payload["vlm_backend"] == "pasaana"
    assert config_payload["ollama_endpoint"] == ""
    assert config_payload["ollama_endpoint_env"] == "SO101_VLM_ENDPOINT"
    assert config_payload["vlm_model"] == "llava:latest"
    assert config_payload["vlm_model_env"] == "SO101_VLM_MODEL"
    assert config_payload["output_schema"] == [
        "target_name",
        "target_visible",
        "target_location",
        "distractors",
        "confidence",
        "recommended_action",
        "risk_notes",
    ]


def test_phase24_multiview_profile_logs_hand_and_side(tmp_path, monkeypatch):
    capture_dir = tmp_path / "captures"
    grounding_dir = tmp_path / "grounding"

    def fake_capture_task_scene(args):
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        image_path = out_dir / f"{args.scene_name}.png"
        metadata_path = out_dir / f"{args.scene_name}.json"
        role = args.camera_role
        base_color = {"top": (210, 190, 160), "hand": (120, 120, 120), "side": (90, 90, 90)}[role]
        image = Image.new("RGB", (320, 180), color=base_color)
        if role == "top":
            draw = ImageDraw.Draw(image)
            draw.rectangle((70, 102, 190, 122), fill=(240, 240, 240))
            draw.rectangle((150, 102, 190, 122), fill=(40, 90, 220))
            draw.rectangle((150, 50, 182, 110), fill=(255, 120, 180))
        image.save(image_path)
        metadata_path.write_text(
            json.dumps(
                {
                    "scene_name": args.scene_name,
                    "camera_index": {"top": 2, "hand": 0, "side": 1}[role],
                    "camera_role": role,
                    "image_path": str(image_path),
                    "source_type": "opencv",
                }
            ),
            encoding="utf-8",
        )
        return image_path, metadata_path

    def fake_scene_observer(*, image_path, **kwargs):
        del kwargs
        assert image_path.endswith("step_000_top_original.png")
        return {
            "status": "success",
            "vlm_backend": "mock",
            "image": {"image_path": image_path, "image_valid": True},
            "raw_response": '{"target_name":"pen","target_visible":true,"target_location":"front center","distractors":[],"confidence":0.82,"recommended_action":"approach","risk_notes":[]}',
            "vlm_scene_observation": {
                "target_name": "pen",
                "target_visible": True,
                "target_location": "front center",
                "distractors": [],
                "confidence": 0.82,
                "recommended_action": "approach",
                "risk_notes": [],
            },
            "validation": {"valid": True},
            "error_message": "",
        }

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "capture_task_scene", fake_capture_task_scene)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "run_vlm_scene_observer_with_mock", fake_scene_observer)

    summary, _, _ = so101_vlm_primitive_motion_module._load_live_grounding_summary(
        instruction="penを取って",
        target_name="pen",
        max_steps=5,
        confidence_threshold=0.6,
        grounding_log_dir=grounding_dir,
        capture_dir=capture_dir,
        step_index=0,
        camera_role="overhead",
        camera_config="results/camera_config.json",
        camera_index=None,
        camera_profile="default_multiview",
        camera_profiles_path="configs/so101_lab/vlm_primitive/camera_profiles.json",
        geometry_camera="top",
        vlm_backend="mock",
        vlm_config_path="configs/so101_lab/vlm/scene_observer_v1.json",
        ollama_endpoint=None,
        vlm_model=None,
        scene_observer_image_mode="original",
    )

    assert summary["camera_profile"] == "default_multiview"
    assert summary["geometry_camera"] == "top"
    assert summary["enabled_camera_roles"] == ["top", "hand", "side"]
    assert summary["original_image_path"].endswith("step_000_top_original.png")
    assert summary["top_frame_path"].endswith("step_000_top_original.png")
    assert summary["hand_frame_path"].endswith("step_000_hand_original.png")
    assert summary["side_frame_path"].endswith("step_000_side_original.png")
    assert summary["top_source_type"] == "opencv"
    assert summary["hand_source_type"] == "opencv"
    assert summary["side_source_type"] == "opencv"
    assert summary["top_frame_available"] is True
    assert summary["hand_frame_available"] is True
    assert summary["side_frame_available"] is True
    assert summary["top_frame_width"] == 320
    assert summary["hand_frame_height"] == 180
    assert summary["hand_camera_available"] is True
    assert summary["side_camera_available"] is True
    assert summary["vlm_candidate_image_path"].endswith("step_000_candidate_image.png")


def test_phase24_vla_receiver_top_frame_drives_geometry_and_hand_side_are_log_only(tmp_path, monkeypatch):
    capture_dir = tmp_path / "captures"
    grounding_dir = tmp_path / "grounding"
    seen_scene_observer_paths = []

    def fake_capture_task_scene(args):
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        image_path = out_dir / f"{args.scene_name}.png"
        metadata_path = out_dir / f"{args.scene_name}.json"
        role = args.camera_role
        image = Image.new("RGB", (320, 180), color=(210, 190, 160))
        draw = ImageDraw.Draw(image)
        if role == "top":
            draw.rectangle((70, 102, 190, 122), fill=(240, 240, 240))
            draw.rectangle((150, 102, 190, 122), fill=(40, 90, 220))
            draw.rectangle((150, 50, 182, 110), fill=(255, 120, 180))
        else:
            draw.rectangle((10, 10, 40, 40), fill=(50, 50, 50))
        image.save(image_path)
        metadata_path.write_text(
            json.dumps(
                {
                    "scene_name": args.scene_name,
                    "camera_index": None,
                    "camera_role": role,
                    "image_path": str(image_path),
                    "source_type": "vla_receiver",
                    "server_address": "192.168.0.10",
                    "port": {"top": 5555, "hand": 5556, "side": 5557}[role],
                    "camera_name": {"top": "overhead", "hand": "wrist", "side": "side"}[role],
                }
            ),
            encoding="utf-8",
        )
        return image_path, metadata_path

    def fake_scene_observer(*, image_path, **kwargs):
        del kwargs
        seen_scene_observer_paths.append(image_path)
        assert image_path.endswith("step_000_top_original.png")
        return {
            "status": "success",
            "vlm_backend": "mock",
            "image": {"image_path": image_path, "image_valid": True},
            "raw_response": '{"target_name":"pen","target_visible":true,"target_location":"front center","distractors":[],"confidence":0.82,"recommended_action":"approach","risk_notes":[]}',
            "vlm_scene_observation": {
                "target_name": "pen",
                "target_visible": True,
                "target_location": "front center",
                "distractors": [],
                "confidence": 0.82,
                "recommended_action": "approach",
                "risk_notes": [],
            },
            "validation": {"valid": True},
            "error_message": "",
        }

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "capture_task_scene", fake_capture_task_scene)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "run_vlm_scene_observer_with_mock", fake_scene_observer)

    summary, _, _ = so101_vlm_primitive_motion_module._load_live_grounding_summary(
        instruction="penを取って",
        target_name="pen",
        max_steps=5,
        confidence_threshold=0.6,
        grounding_log_dir=grounding_dir,
        capture_dir=capture_dir,
        step_index=0,
        camera_role="overhead",
        camera_config="results/camera_config.json",
        camera_index=None,
        camera_profile="default_multiview_vla_receiver",
        camera_profiles_path="configs/so101_lab/vlm_primitive/camera_profiles.json",
        geometry_camera="top",
        vlm_backend="mock",
        vlm_config_path="configs/so101_lab/vlm/scene_observer_v1.json",
        ollama_endpoint=None,
        vlm_model=None,
        scene_observer_image_mode="original",
    )

    assert seen_scene_observer_paths == [str(capture_dir / "step_000_top_original.png")]
    assert summary["original_image_path"].endswith("step_000_top_original.png")
    assert summary["top_source_type"] == "vla_receiver"
    assert summary["hand_source_type"] == "vla_receiver"
    assert summary["side_source_type"] == "vla_receiver"
    assert summary["top_frame_available"] is True
    assert summary["hand_frame_available"] is True
    assert summary["side_frame_available"] is True
    assert summary["top_frame_path"].endswith("step_000_top_original.png")
    assert summary["hand_frame_path"].endswith("step_000_hand_original.png")
    assert summary["side_frame_path"].endswith("step_000_side_original.png")
    assert Path(summary["hand_frame_path"]).exists()
    assert Path(summary["side_frame_path"]).exists()
    assert summary["cv_pen_candidates"]
    assert summary["cv_gripper_marker_candidates"]


def test_phase24_state_machine_dry_run_uses_top_internal_role_and_target_profile(tmp_path, monkeypatch):
    def fake_capture_task_scene(args):
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        image_path = out_dir / f"{args.scene_name}.png"
        metadata_path = out_dir / f"{args.scene_name}.json"
        image = Image.new("RGB", (320, 180), color=(210, 190, 160))
        draw = ImageDraw.Draw(image)
        draw.rectangle((70, 102, 190, 122), fill=(240, 240, 240))
        draw.rectangle((150, 102, 190, 122), fill=(40, 90, 220))
        draw.rectangle((150, 50, 182, 110), fill=(255, 120, 180))
        image.save(image_path)
        metadata_path.write_text(
            json.dumps(
                {
                    "scene_name": args.scene_name,
                    "camera_index": None,
                    "camera_role": args.camera_role,
                    "image_path": str(image_path),
                    "source_type": "vla_receiver",
                    "server_address": "192.168.11.3",
                    "port": 5562,
                    "camera_name": "overhead",
                }
            ),
            encoding="utf-8",
        )
        return image_path, metadata_path

    def fake_scene_observer(**kwargs):
        del kwargs
        return {
            "status": "success",
            "vlm_backend": "mock",
            "image": {"image_valid": True},
            "raw_response": '{"target_name":"sponge","target_visible":true,"target_location":"front center","distractors":[],"confidence":0.82,"recommended_action":"approach","risk_notes":[]}',
            "vlm_scene_observation": {
                "target_name": "sponge",
                "target_visible": True,
                "target_location": "front center",
                "distractors": [],
                "confidence": 0.82,
                "recommended_action": "approach",
                "risk_notes": [],
            },
            "validation": {"valid": True},
            "error_message": "",
        }

    def fake_candidate_selector(**kwargs):
        del kwargs
        return {
            "status": "success",
            "selection": {
                "pen_candidate_id": "pen_candidate_01",
                "pen_confidence": 0.9,
                "pen_reason": "lock target",
                "gripper_marker_candidate_id": "gripper_marker_candidate_01",
                "gripper_marker_confidence": 0.9,
                "gripper_marker_reason": "lock marker",
            },
            "validation": {"valid": True},
            "error_message": "",
        }

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "capture_task_scene", fake_capture_task_scene)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "run_vlm_scene_observer_with_mock", fake_scene_observer)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "run_vlm_candidate_selector_with_mock", fake_candidate_selector)

    summary, _, _ = run_so101_vlm_primitive_reach_module.run_so101_vlm_primitive_reach(
        instruction="spongeを取って",
        target_name="sponge",
        max_steps=1,
        confidence_threshold=0.6,
        primitive_preset_path=Path("configs/so101_lab/vlm_primitive/primitive_motor_presets.json"),
        selection_mode="state_machine",
        dry_run=True,
        i_understand_this_will_move_robot=False,
        log_dir=tmp_path / "primitive_reach",
        camera_role="overhead",
        camera_profile="overhead_only_vla_receiver",
        camera_profiles_path="configs/so101_lab/vlm_primitive/camera_profiles.json",
        geometry_camera="top",
        vlm_backend="mock",
        vlm_config_path="configs/so101_lab/vlm/scene_observer_v1.json",
        target_profile_name="blue_marked_sponge",
    )

    assert summary["camera_profile"] == "overhead_only_vla_receiver"
    assert summary["enabled_camera_roles"] == ["top"]
    assert summary["geometry_camera"] == "top"
    assert summary["resolved_top_internal_role"] == "top"
    assert summary["resolved_top_remote_role"] == "overhead"
    assert summary["resolved_top_server_address"] == "192.168.11.3"
    assert summary["resolved_top_port"] == 5562
    assert summary["target_profile_name"] == "blue_marked_sponge"
    assert summary["resolved_target_profile_name"] == "blue_marked_sponge"
    assert summary["dry_run_motion_executed"] is False
    assert summary["action_would_execute"] in {"move_left_tiny", "move_forward_tiny", "move_right_tiny", "stop"}
    assert summary["top_camera_available"] is True
    assert summary["top_frame_available"] is True
    assert summary["top_frame_path"]
    assert Path(summary["top_frame_path"]).exists()
    assert (Path(summary["run_dir"]) / "captures" / "preflight_top.png").exists()


def test_phase24_state_machine_dry_run_continues_until_max_steps_when_not_stopped(tmp_path, monkeypatch):
    catalog_payload = json.loads(Path("configs/so101_lab/vlm_primitive/primitive_motor_presets.json").read_text(encoding="utf-8"))
    catalog_payload["presets"]["move_forward_small"]["enabled"] = True
    catalog_path = tmp_path / "tiny_catalog.json"
    catalog_path.write_text(json.dumps(catalog_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    call_count = {"count": 0}

    def fake_capture_multiview_frames(**kwargs):
        capture_dir = Path(kwargs["capture_dir"])
        capture_dir.mkdir(parents=True, exist_ok=True)
        preflight_path = capture_dir / "preflight_top.png"
        Image.new("RGB", (640, 480), color=(128, 128, 128)).save(preflight_path)
        return (
            {
                "camera_profile": "overhead_only_vla_receiver",
                "geometry_camera": "top",
                "enabled_camera_roles": ["top"],
                "camera_results": {
                    "top": {
                        "role": "top",
                        "image_path": str(preflight_path),
                        "metadata_path": str(capture_dir / "preflight_top.json"),
                        "camera_index": None,
                        "source_type": "vla_receiver",
                        "available": True,
                        "frame_width": 640,
                        "frame_height": 480,
                        "mean_brightness": 128.0,
                    }
                },
            },
            [],
        )

    def fake_live_grounding_summary(**kwargs):
        step_index = kwargs["step_index"]
        grounding_dir = Path(kwargs["grounding_log_dir"])
        capture_dir = Path(kwargs["capture_dir"])
        grounding_dir.mkdir(parents=True, exist_ok=True)
        capture_dir.mkdir(parents=True, exist_ok=True)
        top_path = capture_dir / f"step_{step_index:03d}_top_original.png"
        debug_path = capture_dir / f"step_{step_index:03d}_detection_debug.png"
        candidate_path = capture_dir / f"step_{step_index:03d}_candidate_image.png"
        Image.new("RGB", (640, 480), color=(128, 128, 128)).save(top_path)
        Image.new("RGB", (640, 480), color=(128, 128, 128)).save(debug_path)
        Image.new("RGB", (640, 480), color=(128, 128, 128)).save(candidate_path)
        call_count["count"] += 1
        return {
            "phase": "grounding_live_scene_observer",
            "grounding_phase": "live_camera_scene_observer",
            "grounding_dry_run": False,
            "camera_profile": "overhead_only_vla_receiver",
            "geometry_camera": "top",
            "enabled_camera_roles": ["top"],
            "target_profile_name": "blue_marked_sponge",
            "camera_results": {},
            "top_frame_path": str(top_path),
            "top_frame_available": True,
            "top_camera_available": True,
            "top_frame_width": 640,
            "top_frame_height": 480,
            "original_image_path": str(top_path),
            "detection_debug_image_path": str(debug_path),
            "vlm_candidate_image_path": str(candidate_path),
            "image_path": str(top_path),
            "capture_path": str(top_path),
            "camera_index": None,
            "selected_geometry_action": "move_forward_tiny",
            "geometry_action": "move_forward_tiny",
            "state_machine_stop_reason": "",
            "stop_reason": "",
            "pregrasp_geometry_reason": "continue forward",
            "pregrasp_geometry_valid": True,
            "pregrasp_dx_px": 10.0,
            "pregrasp_dy_px": -120.0,
            "x_align_threshold_px": 60,
            "y_align_threshold_px": 80,
            "pregrasp_overlap_margin_x_px": 45,
            "pregrasp_overlap_margin_y_px": 80,
            "stop_dx_threshold_px": 45,
            "stop_dy_threshold_px": 80,
            "inside_expanded_bbox": False,
            "center_stop_condition_met": False,
            "gripper_marker_center_inside_expanded_pen_bbox": False,
            "marker_passed_target_y": False,
            "locked_target_active": True,
            "locked_target_bbox_xyxy": [300, 220, 360, 280],
            "locked_target_center_xy": [330.0, 250.0],
            "selected_pen_center_xy": [330.0, 250.0],
            "selected_pen_bbox_xyxy": [300, 220, 360, 280],
            "selected_gripper_marker_center_xy": [340.0, 130.0],
            "selected_gripper_marker_bbox_xyxy": [332, 90, 348, 170],
            "pen_candidate_valid": True,
            "gripper_marker_candidate_valid": True,
            "pen_visible_cv": True,
            "gripper_marker_visible_cv": True,
            "gripper_marker_visible": True,
            "marker_selection_source": "opencv_tracking",
            "marker_tracking_distance_px": 5.0,
            "marker_tracking_confidence": 0.9,
            "marker_lost_count": 0,
            "marker_reacquire_requested": False,
            "vlm_called_this_step": step_index == 0,
            "vlm_call_reason": "locked_target_active" if step_index > 0 else "locked_target_missing",
            "target_selection_source": "locked_target" if step_index > 0 else "vlm_initial",
            "previous_marker_center_xy": [340.0, 130.0] if step_index > 0 else None,
            "scene_observer_path": str(grounding_dir / f"step_{step_index:03d}_scene_observation.json"),
            "wrist_motor_block_visible": False,
            "wrist_motor_block_confidence": 0.0,
            "wrist_motor_relative_position": "unknown",
            "wrist_motor_distance_band": "unknown",
            "pregrasp_ready": False,
            "stop_recommended": False,
            "reobserve_recommended": False,
            "risk": "low",
            "wrist_motor_reason": "",
        }, grounding_dir / f"step_{step_index:03d}_summary.json", grounding_dir / f"step_{step_index:03d}_summary.md"

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "_capture_multiview_frames", fake_capture_multiview_frames)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "_load_live_grounding_summary", fake_live_grounding_summary)

    summary, _, _ = run_so101_vlm_primitive_reach_module.run_so101_vlm_primitive_reach(
        instruction="spongeを取って",
        target_name="sponge",
        max_steps=3,
        confidence_threshold=0.6,
        primitive_preset_path=catalog_path,
        selection_mode="state_machine",
        dry_run=True,
        i_understand_this_will_move_robot=False,
        log_dir=tmp_path / "primitive_reach",
        camera_role="overhead",
        camera_profile="overhead_only_vla_receiver",
        camera_profiles_path="configs/so101_lab/vlm_primitive/camera_profiles.json",
        geometry_camera="top",
        vlm_backend="mock",
        vlm_config_path="configs/so101_lab/vlm/scene_observer_v1.json",
        target_profile_name="blue_marked_sponge",
    )

    assert summary["steps_evaluated"] == 3
    assert summary["steps_executed"] == 0
    assert summary["primitive_sequence"] == ["move_forward_small", "move_forward_small", "move_forward_small"]
    assert call_count["count"] == 3


def test_phase24_multiview_profile_errors_when_top_camera_is_missing(tmp_path, monkeypatch):
    def fake_capture_task_scene(args):
        if args.camera_role == "top":
            raise RuntimeError("camera offline")
        raise AssertionError("non-geometry cameras should not matter after top failure")

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "capture_task_scene", fake_capture_task_scene)

    summary, _, _ = so101_vlm_primitive_motion_module._load_live_grounding_summary(
        instruction="penを取って",
        target_name="pen",
        max_steps=5,
        confidence_threshold=0.6,
        grounding_log_dir=tmp_path / "grounding",
        capture_dir=tmp_path / "captures",
        step_index=0,
        camera_role="overhead",
        camera_config="results/camera_config.json",
        camera_index=None,
        camera_profile="default_multiview",
        camera_profiles_path="configs/so101_lab/vlm_primitive/camera_profiles.json",
        geometry_camera="top",
        vlm_backend="mock",
        vlm_config_path="configs/so101_lab/vlm/scene_observer_v1.json",
        ollama_endpoint=None,
        vlm_model=None,
        scene_observer_image_mode="original",
    )

    assert summary["grounding_error"] == "capture_failed: top camera unavailable: camera offline"


def test_phase24_multiview_profile_warns_when_hand_camera_is_missing(tmp_path, monkeypatch):
    capture_dir = tmp_path / "captures"
    grounding_dir = tmp_path / "grounding"

    def fake_capture_task_scene(args):
        if args.camera_role == "hand":
            raise RuntimeError("hand stream offline")
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        image_path = out_dir / f"{args.scene_name}.png"
        metadata_path = out_dir / f"{args.scene_name}.json"
        role = args.camera_role
        image = Image.new("RGB", (320, 180), color=(200, 200, 200))
        if role == "top":
            draw = ImageDraw.Draw(image)
            draw.rectangle((70, 102, 190, 122), fill=(240, 240, 240))
            draw.rectangle((150, 102, 190, 122), fill=(40, 90, 220))
            draw.rectangle((150, 50, 182, 110), fill=(255, 120, 180))
        image.save(image_path)
        metadata_path.write_text(
            json.dumps({"scene_name": args.scene_name, "camera_index": 1, "camera_role": role, "image_path": str(image_path)}),
            encoding="utf-8",
        )
        return image_path, metadata_path

    def fake_scene_observer(**kwargs):
        del kwargs
        return {
            "status": "success",
            "vlm_backend": "mock",
            "image": {"image_valid": True},
            "raw_response": '{"target_name":"pen","target_visible":true,"target_location":"front center","distractors":[],"confidence":0.82,"recommended_action":"approach","risk_notes":[]}',
            "vlm_scene_observation": {
                "target_name": "pen",
                "target_visible": True,
                "target_location": "front center",
                "distractors": [],
                "confidence": 0.82,
                "recommended_action": "approach",
                "risk_notes": [],
            },
            "validation": {"valid": True},
            "error_message": "",
        }

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "capture_task_scene", fake_capture_task_scene)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "run_vlm_scene_observer_with_mock", fake_scene_observer)

    summary, _, _ = so101_vlm_primitive_motion_module._load_live_grounding_summary(
        instruction="penを取って",
        target_name="pen",
        max_steps=5,
        confidence_threshold=0.6,
        grounding_log_dir=grounding_dir,
        capture_dir=capture_dir,
        step_index=0,
        camera_role="overhead",
        camera_config="results/camera_config.json",
        camera_index=None,
        camera_profile="default_multiview",
        camera_profiles_path="configs/so101_lab/vlm_primitive/camera_profiles.json",
        geometry_camera="top",
        vlm_backend="mock",
        vlm_config_path="configs/so101_lab/vlm/scene_observer_v1.json",
        ollama_endpoint=None,
        vlm_model=None,
        scene_observer_image_mode="original",
    )

    assert summary["grounding_error"] == ""
    assert summary["hand_camera_available"] is False
    assert summary["side_camera_available"] is True
    assert any("hand camera unavailable" in warning for warning in summary["camera_warnings"])


def test_phase24_without_camera_profile_keeps_legacy_camera_index(tmp_path, monkeypatch):
    seen = {}

    def fake_capture_task_scene(args):
        seen["camera_index"] = args.camera_index
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        image_path = out_dir / f"{args.scene_name}.png"
        metadata_path = out_dir / f"{args.scene_name}.json"
        image = Image.new("RGB", (320, 180), color=(210, 190, 160))
        draw = ImageDraw.Draw(image)
        draw.rectangle((70, 102, 190, 122), fill=(240, 240, 240))
        draw.rectangle((150, 102, 190, 122), fill=(40, 90, 220))
        draw.rectangle((150, 50, 182, 110), fill=(255, 120, 180))
        image.save(image_path)
        metadata_path.write_text(
            json.dumps({"scene_name": args.scene_name, "camera_index": 7, "camera_role": args.camera_role, "image_path": str(image_path)}),
            encoding="utf-8",
        )
        return image_path, metadata_path

    def fake_scene_observer(**kwargs):
        del kwargs
        return {
            "status": "success",
            "vlm_backend": "mock",
            "image": {"image_valid": True},
            "raw_response": '{"target_name":"pen","target_visible":true,"target_location":"front center","distractors":[],"confidence":0.82,"recommended_action":"approach","risk_notes":[]}',
            "vlm_scene_observation": {
                "target_name": "pen",
                "target_visible": True,
                "target_location": "front center",
                "distractors": [],
                "confidence": 0.82,
                "recommended_action": "approach",
                "risk_notes": [],
            },
            "validation": {"valid": True},
            "error_message": "",
        }

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "capture_task_scene", fake_capture_task_scene)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "run_vlm_scene_observer_with_mock", fake_scene_observer)

    summary, _, _ = so101_vlm_primitive_motion_module._load_live_grounding_summary(
        instruction="penを取って",
        target_name="pen",
        max_steps=5,
        confidence_threshold=0.6,
        grounding_log_dir=tmp_path / "grounding",
        capture_dir=tmp_path / "captures",
        step_index=0,
        camera_role="overhead",
        camera_config="results/camera_config.json",
        camera_index=7,
        vlm_backend="mock",
        vlm_config_path="configs/so101_lab/vlm/scene_observer_v1.json",
        ollama_endpoint=None,
        vlm_model=None,
        scene_observer_image_mode="original",
    )

    assert seen["camera_index"] == 7
    assert summary["camera_profile"] == ""
    assert summary["camera_index"] == 7
    assert summary["original_image_path"].endswith("step_000.png")


def test_vlm_ollama_model_normalization_prefers_latest_tag():
    class _FakeResponse:
        def __init__(self, models):
            self._models = models

        def raise_for_status(self):
            return None

        def json(self):
            return {"models": [{"name": model} for model in self._models]}

    class _FakeSession:
        def __init__(self, models):
            self.models = models

        def get(self, url, timeout):
            return _FakeResponse(self.models)

    client = OllamaVLMClient(
        model="llava",
        endpoint="http://localhost:11434/api/chat",
        session=_FakeSession(["llava:latest", "qwen2.5:7b"]),
    )
    ok, message = client.preflight_check()

    assert ok is True
    assert client.requested_model == "llava"
    assert client.resolved_model == "llava:latest"
    assert client.model_normalized is True
    assert client.model == "llava:latest"
    assert "Normalized model 'llava' to 'llava:latest'" in message


def test_vlm_ollama_model_normalization_preserves_exact_latest_tag():
    class _FakeResponse:
        def __init__(self, models):
            self._models = models

        def raise_for_status(self):
            return None

        def json(self):
            return {"models": [{"name": model} for model in self._models]}

    class _FakeSession:
        def __init__(self, models):
            self.models = models

        def get(self, url, timeout):
            return _FakeResponse(self.models)

    client = OllamaVLMClient(
        model="llava:latest",
        endpoint="http://localhost:11434/api/chat",
        session=_FakeSession(["llava:latest", "qwen2.5:7b"]),
    )
    ok, message = client.preflight_check()

    assert ok is True
    assert client.requested_model == "llava:latest"
    assert client.resolved_model == "llava:latest"
    assert client.model_normalized is False
    assert client.model == "llava:latest"
    assert message == ""
    assert "Ollama" in OllamaVLMClient.__name__
    readme_text = Path("results/so101_lab/vlm/README.md").read_text(encoding="utf-8")
    assert "CLI > config JSON > env var > safe default" in readme_text
    assert "SO101_VLM_ENDPOINT" in readme_text
    assert "SO101_VLM_MODEL" in readme_text


def test_vlm_pasaana_resolution_prefers_cli_config_env_default(monkeypatch):
    monkeypatch.setenv("SO101_VLM_ENDPOINT", "http://env-endpoint:11434/api/chat")
    monkeypatch.setenv("SO101_VLM_MODEL", "env-model")
    config_payload = {
        "ollama_endpoint": "http://config-endpoint:11434/api/chat",
        "ollama_endpoint_env": "SO101_VLM_ENDPOINT",
        "vlm_model": "config-model",
        "vlm_model_env": "SO101_VLM_MODEL",
    }

    endpoint, endpoint_source = resolve_vlm_endpoint("http://cli-endpoint:11434/api/chat", config_payload)
    model, model_source = resolve_vlm_model("cli-model", config_payload)
    config_endpoint, config_endpoint_source = resolve_vlm_endpoint(None, config_payload)
    config_model, config_model_source = resolve_vlm_model(None, config_payload)
    env_endpoint, env_endpoint_source = resolve_vlm_endpoint(
        None, {"ollama_endpoint": "", "ollama_endpoint_env": "SO101_VLM_ENDPOINT"}
    )
    env_model, env_model_source = resolve_vlm_model(None, {"vlm_model": "", "vlm_model_env": "SO101_VLM_MODEL"})
    monkeypatch.delenv("SO101_VLM_ENDPOINT")
    monkeypatch.delenv("SO101_VLM_MODEL")
    default_endpoint, default_endpoint_source = resolve_vlm_endpoint(
        None, {"ollama_endpoint": "", "ollama_endpoint_env": "SO101_VLM_ENDPOINT"}
    )
    default_model, default_model_source = resolve_vlm_model(None, {"vlm_model": "", "vlm_model_env": "SO101_VLM_MODEL"})

    assert endpoint == "http://cli-endpoint:11434/api/chat"
    assert endpoint_source == "cli"
    assert model == "cli-model"
    assert model_source == "cli"
    assert config_endpoint == "http://config-endpoint:11434/api/chat"
    assert config_endpoint_source == "config"
    assert config_model == "config-model"
    assert config_model_source == "config"
    assert env_endpoint == "http://env-endpoint:11434/api/chat"
    assert env_endpoint_source == "env:SO101_VLM_ENDPOINT"
    assert env_model == "env-model"
    assert env_model_source == "env:SO101_VLM_MODEL"
    assert default_endpoint == "http://localhost:11434/api/chat"
    assert default_endpoint_source == "default"
    assert default_model == "llava"
    assert default_model_source == "default"


def test_vlm_pasaana_connection_check_uses_resolved_endpoint_and_model(monkeypatch, tmp_path):
    config_path = tmp_path / "pasaana_scene_observer.json"
    config_path.write_text(
        json.dumps(
            {
                "config_name": "pasaana_scene_observer_v1",
                "vlm_backend": "pasaana",
                "ollama_endpoint": "",
                "ollama_endpoint_env": "SO101_VLM_ENDPOINT",
                "vlm_model": "",
                "vlm_model_env": "SO101_VLM_MODEL",
                "task_instruction": "Grasp the pen.",
                "target_name": "pen",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("SO101_VLM_ENDPOINT", "http://env-endpoint:11434/api/chat")
    monkeypatch.setenv("SO101_VLM_MODEL", "env-model")

    captured: dict[str, str] = {}

    def fake_preflight(self):
        captured["endpoint"] = self.endpoint
        captured["model"] = self.model
        return True, ""

    monkeypatch.setattr(OllamaVLMClient, "preflight_check", fake_preflight, raising=True)

    exit_code = run_check_so101_vlm_pasaana_connection(
        [
            "--dry_run",
            "false",
            "--config_path",
            str(config_path),
        ]
    )

    assert exit_code == 0
    assert captured["endpoint"] == "http://env-endpoint:11434/api/chat"
    assert captured["model"] == "env-model"


def test_vlm_scene_observer_batch_eval_template_exists():
    config_path = Path("configs/so101_lab/vlm/scene_observer_batch_eval_v1.json")
    script_path = Path("scripts/evaluate_so101_vlm_scene_observer_batch.py")
    build_script_path = Path("scripts/build_so101_vlm_batch_eval_config_from_images.py")
    readme_text = Path("results/so101_lab/vlm/README.md").read_text(encoding="utf-8")

    assert config_path.exists()
    assert script_path.exists()
    assert build_script_path.exists()
    config_payload = json.loads(config_path.read_text(encoding="utf-8"))
    assert config_payload["config_name"] == "scene_observer_batch_eval_v1"
    assert config_payload["vlm_backend"] == "pasaana"
    assert config_payload["default_ollama_endpoint"] == "http://localhost:11434/api/chat"
    assert config_payload["default_vlm_model"] == "llava:latest"
    assert len(config_payload["samples"]) >= 2
    assert "Phase 4" in readme_text
    assert "batch_results.json" in readme_text
    assert "batch_summary.json" in readme_text


def test_run_so101_act_rollout_with_vlm_metadata_dry_run_generates_metadata(tmp_path):
    output_root = tmp_path / "vlm_rollout_metadata"
    script_path = Path("scripts/run_so101_act_rollout_with_vlm_metadata.py")

    assert script_path.exists()

    subprocess.run(
        [
            "uv",
            "run",
            "scripts/run_so101_act_rollout_with_vlm_metadata.py",
            "--rollout_config",
            "configs/so101_lab/rollout/act_object_target_grasp_v1_10demo_200step_safety_rollout.json",
            "--task_instruction",
            "Grasp the pen.",
            "--target_name",
            "pen",
            "--scene_name",
            "pen_rollout_precheck",
            "--vlm_backend",
            "mock",
            "--vlm_config",
            "configs/so101_lab/vlm/scene_observer_v1.json",
            "--camera_role",
            "overhead",
            "--camera_config",
            "results/camera_config.json",
            "--scene_capture_mode",
            "placeholder",
            "--vlm_dry_run",
            "true",
            "--execute_rollout",
            "true",
            "--output_root",
            str(output_root),
            "--dry_run",
            "true",
        ],
        check=True,
        cwd=Path.cwd(),
    )

    run_dirs = sorted(output_root.iterdir())
    assert run_dirs
    run_dir = run_dirs[-1]
    metadata_path = run_dir / "metadata.json"
    readme_path = run_dir / "README.md"

    assert metadata_path.exists()
    assert readme_path.exists()

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["scene_observation_path"]
    assert metadata["rollout_executed"] is False
    assert metadata["scene_capture_mode"] == "placeholder"
    assert metadata["scene_capture_actual_mode"] == "placeholder"
    assert metadata["vlm_backend"] == "mock"
    assert metadata["vlm_dry_run"] is True
    assert metadata["requested_vlm_model"] == "llava"
    assert metadata["resolved_vlm_model"] == "llava"
    assert metadata["vlm_model_normalized"] is False
    assert metadata["vlm_safety_gate_enabled"] is False
    assert metadata["vlm_safety_gate_passed"] is True
    assert metadata["vlm_safety_gate_reasons"] == []
    assert metadata["min_vlm_confidence"] == 0.5
    assert metadata["require_target_visible"] is True
    assert metadata["require_validation_valid"] is True
    assert metadata["execute_rollout"] is True
    assert metadata["rollout_executed"] is False
    assert metadata["rollout_skip_reason"] == "dry_run is true"
    assert metadata["rollout_returncode"] is None
    assert metadata["rollout_stdout_path"]
    assert metadata["rollout_stderr_path"]
    assert isinstance(metadata["rollout_command_argv"], list)
    assert metadata["rollout_command_argv"][0] == "./.venv/bin/lerobot-rollout"
    assert "--policy.type=act" in metadata["rollout_command_argv"]
    assert "--policy.pretrained_path=results/so101_lab/act_train/object_target_grasp_v1_10demo_act_200step_run/checkpoints/000200/pretrained_model" in metadata["rollout_command_argv"]
    assert "--policy.input_features={\"observation.state\": {\"type\": \"STATE\", \"shape\": [6]}, \"observation.environment_state\": {\"type\": \"ENV\", \"shape\": [6]}}" in metadata["rollout_command_argv"]
    assert "--policy.output_features={\"action\": {\"type\": \"ACTION\", \"shape\": [6]}}" in metadata["rollout_command_argv"]
    assert "--robot.id=so101_follower" in metadata["rollout_command_argv"]
    assert "--dataset.repo_id=k-uryu/rollout_so101_object_target_grasp_v1_10demo_act_200step_safety" in metadata["rollout_command_argv"]
    assert metadata["note"] == "VLM observation is logged for metadata only and does not affect ACT actions."
    assert Path(metadata["scene_image_path"]).exists()
    assert Path(metadata["scene_metadata_path"]).exists()
    assert Path(metadata["scene_observation_path"]).exists()
    assert Path(metadata["rollout_stdout_path"]).exists()
    assert Path(metadata["rollout_stderr_path"]).exists()
    assert "VLM observation is logged for metadata only and does not affect ACT actions." in readme_path.read_text(encoding="utf-8")
    readme_text = Path("results/so101_lab/vlm/README.md").read_text(encoding="utf-8")
    assert "Phase 5" in readme_text
    assert "--execute_rollout true" in readme_text


def test_run_so101_act_rollout_with_vlm_metadata_execute_rollout_false_skips_rollout(tmp_path):
    output_root = tmp_path / "vlm_rollout_metadata"

    exit_code = run_so101_act_rollout_with_vlm_metadata_module.run_so101_act_rollout_with_vlm_metadata(
        [
            "--rollout_config",
            "configs/so101_lab/rollout/act_object_target_grasp_v1_10demo_200step_safety_rollout.json",
            "--task_instruction",
            "Grasp the pen.",
            "--target_name",
            "pen",
            "--scene_name",
            "pen_rollout_precheck_skip",
            "--vlm_backend",
            "mock",
            "--vlm_config",
            "configs/so101_lab/vlm/scene_observer_v1.json",
            "--camera_role",
            "overhead",
            "--camera_config",
            "results/camera_config.json",
            "--scene_capture_mode",
            "placeholder",
            "--vlm_dry_run",
            "true",
            "--output_root",
            str(output_root),
            "--dry_run",
            "false",
            "--execute_rollout",
            "false",
        ]
    )

    assert exit_code == 0
    run_dirs = sorted(output_root.iterdir())
    assert run_dirs
    metadata = json.loads((run_dirs[-1] / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["dry_run"] is False
    assert metadata["execute_rollout"] is False
    assert metadata["rollout_executed"] is False
    assert metadata["rollout_skip_reason"] == "execute_rollout is false"
    assert metadata["rollout_returncode"] is None
    assert Path(metadata["rollout_stdout_path"]).exists()
    assert Path(metadata["rollout_stderr_path"]).exists()
    assert "rollout skipped: execute_rollout is false" in Path(metadata["rollout_stdout_path"]).read_text(encoding="utf-8")
    assert Path(metadata["rollout_stderr_path"]).read_text(encoding="utf-8") == ""


def test_evaluate_vlm_safety_gate_blocks_and_passes():
    gate_block = run_so101_act_rollout_with_vlm_metadata_module.evaluate_vlm_safety_gate(
        {
            "validation": {"valid": False},
            "vlm_scene_observation": {
                "target_visible": False,
                "confidence": 0.15,
            },
        },
        enable_vlm_safety_gate=True,
        min_vlm_confidence=0.5,
        require_target_visible=True,
        require_validation_valid=True,
    )
    assert gate_block["vlm_safety_gate_enabled"] is True
    assert gate_block["vlm_safety_gate_passed"] is False
    assert "validation.valid is false" in gate_block["vlm_safety_gate_reasons"]
    assert "target_visible is false" in gate_block["vlm_safety_gate_reasons"]
    assert any("confidence 0.15 < min_vlm_confidence 0.5" in reason for reason in gate_block["vlm_safety_gate_reasons"])

    gate_pass = run_so101_act_rollout_with_vlm_metadata_module.evaluate_vlm_safety_gate(
        {
            "validation": {"valid": True},
            "vlm_scene_observation": {
                "target_visible": True,
                "confidence": 0.82,
            },
        },
        enable_vlm_safety_gate=True,
        min_vlm_confidence=0.5,
        require_target_visible=True,
        require_validation_valid=True,
    )
    assert gate_pass["vlm_safety_gate_enabled"] is True
    assert gate_pass["vlm_safety_gate_passed"] is True
    assert gate_pass["vlm_safety_gate_reasons"] == []


def test_run_so101_act_rollout_with_vlm_metadata_vlm_gate_blocks_rollout(tmp_path, monkeypatch):
    output_root = tmp_path / "vlm_rollout_metadata"

    def fake_scene_observer(*, scene_image_path, scene_observer_dir, task_instruction, target_name, vlm_backend, vlm_config, vlm_dry_run):
        del scene_image_path, task_instruction, target_name, vlm_backend, vlm_config, vlm_dry_run
        scene_observer_dir.mkdir(parents=True, exist_ok=True)
        observation_path = scene_observer_dir / "scene_observation_20260622_000000" / "scene_observation.json"
        observation_path.parent.mkdir(parents=True, exist_ok=True)
        observation_path.write_text(
            json.dumps(
                {
                    "target_visible": False,
                    "target_location": "front center",
                    "confidence": 0.15,
                    "validation": {"valid": False},
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return observation_path

    def fake_rollout_command_candidate(command_argv):
        raise AssertionError("rollout command should not run when VLM gate blocks")

    monkeypatch.setattr(run_so101_act_rollout_with_vlm_metadata_module, "_run_scene_observer", fake_scene_observer)
    monkeypatch.setattr(run_so101_act_rollout_with_vlm_metadata_module, "_run_rollout_command_candidate", fake_rollout_command_candidate)

    exit_code = run_so101_act_rollout_with_vlm_metadata_module.run_so101_act_rollout_with_vlm_metadata(
        [
            "--rollout_config",
            "configs/so101_lab/rollout/act_object_target_grasp_v1_10demo_200step_safety_rollout.json",
            "--task_instruction",
            "Grasp the pen.",
            "--target_name",
            "pen",
            "--scene_name",
            "phase8_gate_block_mock",
            "--vlm_backend",
            "mock",
            "--vlm_config",
            "configs/so101_lab/vlm/scene_observer_v1.json",
            "--camera_role",
            "overhead",
            "--camera_config",
            "results/camera_config.json",
            "--scene_capture_mode",
            "placeholder",
            "--vlm_dry_run",
            "true",
            "--dry_run",
            "false",
            "--execute_rollout",
            "true",
            "--enable_vlm_safety_gate",
            "true",
            "--require_target_visible",
            "true",
            "--require_validation_valid",
            "true",
            "--min_vlm_confidence",
            "0.5",
            "--output_root",
            str(output_root),
        ]
    )

    assert exit_code == 0
    run_dirs = sorted(output_root.iterdir())
    assert run_dirs
    metadata = json.loads((run_dirs[-1] / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["vlm_safety_gate_enabled"] is True
    assert metadata["vlm_safety_gate_passed"] is False
    assert metadata["vlm_safety_gate_reasons"]
    assert metadata["min_vlm_confidence"] == 0.5
    assert metadata["require_target_visible"] is True
    assert metadata["require_validation_valid"] is True
    assert metadata["rollout_executed"] is False
    assert metadata["rollout_skip_reason"] == "vlm_safety_gate_blocked"
    assert "--dataset.push_to_hub=false" in metadata["rollout_command_argv"]


def test_run_so101_act_rollout_with_vlm_metadata_vlm_gate_passes_and_runs_rollout(tmp_path, monkeypatch):
    output_root = tmp_path / "vlm_rollout_metadata"

    def fake_scene_observer(*, scene_image_path, scene_observer_dir, task_instruction, target_name, vlm_backend, vlm_config, vlm_dry_run):
        del scene_image_path, task_instruction, target_name, vlm_backend, vlm_config, vlm_dry_run
        scene_observer_dir.mkdir(parents=True, exist_ok=True)
        observation_path = scene_observer_dir / "scene_observation_20260622_000001" / "scene_observation.json"
        observation_path.parent.mkdir(parents=True, exist_ok=True)
        observation_path.write_text(
            json.dumps(
                {
                    "target_visible": True,
                    "target_location": "front center",
                    "confidence": 0.82,
                    "validation": {"valid": True},
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return observation_path

    def fake_rollout_command_candidate(command_argv):
        assert command_argv[0] == "./.venv/bin/lerobot-rollout"
        return 0, "rollout stdout", "rollout stderr"

    monkeypatch.setattr(run_so101_act_rollout_with_vlm_metadata_module, "_run_scene_observer", fake_scene_observer)
    monkeypatch.setattr(run_so101_act_rollout_with_vlm_metadata_module, "_run_rollout_command_candidate", fake_rollout_command_candidate)

    exit_code = run_so101_act_rollout_with_vlm_metadata_module.run_so101_act_rollout_with_vlm_metadata(
        [
            "--rollout_config",
            "configs/so101_lab/rollout/act_object_target_grasp_v1_10demo_200step_safety_rollout.json",
            "--task_instruction",
            "Grasp the pen.",
            "--target_name",
            "pen",
            "--scene_name",
            "phase8_gate_pass_mock",
            "--vlm_backend",
            "mock",
            "--vlm_config",
            "configs/so101_lab/vlm/scene_observer_v1.json",
            "--camera_role",
            "overhead",
            "--camera_config",
            "results/camera_config.json",
            "--scene_capture_mode",
            "placeholder",
            "--vlm_dry_run",
            "true",
            "--dry_run",
            "false",
            "--execute_rollout",
            "true",
            "--enable_vlm_safety_gate",
            "true",
            "--require_target_visible",
            "true",
            "--require_validation_valid",
            "true",
            "--min_vlm_confidence",
            "0.5",
            "--output_root",
            str(output_root),
        ]
    )

    assert exit_code == 0
    run_dirs = sorted(output_root.iterdir())
    assert run_dirs
    metadata = json.loads((run_dirs[-1] / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["vlm_safety_gate_enabled"] is True
    assert metadata["vlm_safety_gate_passed"] is True
    assert metadata["vlm_safety_gate_reasons"] == []
    assert metadata["rollout_executed"] is True
    assert metadata["rollout_returncode"] == 0
    assert metadata["rollout_skip_reason"] == ""
    assert Path(metadata["rollout_stdout_path"]).read_text(encoding="utf-8") == "rollout stdout"
    assert Path(metadata["rollout_stderr_path"]).read_text(encoding="utf-8") == "rollout stderr"
    assert "Phase 8" in Path("results/so101_lab/vlm/README.md").read_text(encoding="utf-8")


def test_run_so101_act_rollout_with_vlm_metadata_dry_run_blocks_rollout_even_when_gate_passes(
    tmp_path, monkeypatch
):
    output_root = tmp_path / "vlm_rollout_metadata"

    def fake_scene_observer(*, scene_image_path, scene_observer_dir, task_instruction, target_name, vlm_backend, vlm_config, vlm_dry_run):
        del scene_image_path, task_instruction, target_name, vlm_backend, vlm_config, vlm_dry_run
        scene_observer_dir.mkdir(parents=True, exist_ok=True)
        observation_path = scene_observer_dir / "scene_observation_20260622_000002" / "scene_observation.json"
        observation_path.parent.mkdir(parents=True, exist_ok=True)
        observation_path.write_text(
            json.dumps(
                {
                    "target_visible": True,
                    "target_location": "front center",
                    "confidence": 0.82,
                    "validation": {"valid": True},
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return observation_path

    def fake_rollout_command_candidate(command_argv):
        raise AssertionError("rollout command should not run during dry_run")

    monkeypatch.setattr(run_so101_act_rollout_with_vlm_metadata_module, "_run_scene_observer", fake_scene_observer)
    monkeypatch.setattr(run_so101_act_rollout_with_vlm_metadata_module, "_run_rollout_command_candidate", fake_rollout_command_candidate)

    exit_code = run_so101_act_rollout_with_vlm_metadata_module.run_so101_act_rollout_with_vlm_metadata(
        [
            "--rollout_config",
            "configs/so101_lab/rollout/act_object_target_grasp_v1_10demo_200step_safety_rollout.json",
            "--task_instruction",
            "Grasp the pen.",
            "--target_name",
            "pen",
            "--scene_name",
            "phase8_gate_pass_dry_run_mock",
            "--vlm_backend",
            "mock",
            "--vlm_config",
            "configs/so101_lab/vlm/scene_observer_v1.json",
            "--camera_role",
            "overhead",
            "--camera_config",
            "results/camera_config.json",
            "--scene_capture_mode",
            "placeholder",
            "--vlm_dry_run",
            "true",
            "--dry_run",
            "true",
            "--execute_rollout",
            "true",
            "--enable_vlm_safety_gate",
            "true",
            "--require_target_visible",
            "true",
            "--require_validation_valid",
            "true",
            "--min_vlm_confidence",
            "0.5",
            "--output_root",
            str(output_root),
        ]
    )

    assert exit_code == 0
    run_dirs = sorted(output_root.iterdir())
    assert run_dirs
    metadata = json.loads((run_dirs[-1] / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["dry_run"] is True
    assert metadata["vlm_safety_gate_enabled"] is True
    assert metadata["vlm_safety_gate_passed"] is True
    assert metadata["rollout_executed"] is False
    assert metadata["rollout_skip_reason"] == "dry_run is true"


def test_run_so101_act_rollout_with_vlm_metadata_execute_rollout_true_records_rollout_output(
    tmp_path, monkeypatch
):
    output_root = tmp_path / "vlm_rollout_metadata"

    class FakeCompletedProcess:
        def __init__(self):
            self.returncode = 0
            self.terminated = False
            self.killed = False

        def communicate(self, timeout=None):
            del timeout
            return "rollout stdout", "rollout stderr"

        def poll(self):
            return self.returncode

        def terminate(self):
            self.terminated = True

        def kill(self):
            self.killed = True

        def wait(self, timeout=None):
            del timeout
            return self.returncode

    monkeypatch.setattr(run_so101_act_rollout_with_vlm_metadata_module.subprocess, "Popen", lambda *args, **kwargs: FakeCompletedProcess())

    exit_code = run_so101_act_rollout_with_vlm_metadata_module.run_so101_act_rollout_with_vlm_metadata(
        [
            "--rollout_config",
            "configs/so101_lab/rollout/act_object_target_grasp_v1_10demo_200step_safety_rollout.json",
            "--task_instruction",
            "Grasp the pen.",
            "--target_name",
            "pen",
            "--scene_name",
            "pen_rollout_precheck_real",
            "--vlm_backend",
            "pasaana",
            "--vlm_config",
            "configs/so101_lab/vlm/pasaana_scene_observer_v1.json",
            "--camera_role",
            "overhead",
            "--camera_config",
            "results/camera_config.json",
            "--scene_capture_mode",
            "placeholder",
            "--vlm_dry_run",
            "true",
            "--output_root",
            str(output_root),
            "--dry_run",
            "false",
            "--execute_rollout",
            "true",
        ]
    )

    assert exit_code == 0
    run_dirs = sorted(output_root.iterdir())
    assert run_dirs
    metadata = json.loads((run_dirs[-1] / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["dry_run"] is False
    assert metadata["execute_rollout"] is True
    assert metadata["rollout_executed"] is True
    assert metadata["rollout_returncode"] == 0
    assert metadata["rollout_skip_reason"] == ""
    assert metadata["requested_vlm_model"] == "llava:latest"
    assert metadata["resolved_vlm_model"] == "llava:latest"
    assert metadata["vlm_model_normalized"] is False
    assert metadata["rollout_stdout_path"]
    assert metadata["rollout_stderr_path"]
    assert Path(metadata["rollout_stdout_path"]).read_text(encoding="utf-8") == "rollout stdout"
    assert Path(metadata["rollout_stderr_path"]).read_text(encoding="utf-8") == "rollout stderr"


def test_run_so101_act_rollout_with_vlm_metadata_overrides_fps_and_episode_time(tmp_path):
    output_root = tmp_path / "vlm_rollout_metadata"

    exit_code = run_so101_act_rollout_with_vlm_metadata_module.run_so101_act_rollout_with_vlm_metadata(
        [
            "--rollout_config",
            "configs/so101_lab/rollout/act_object_target_grasp_v1_10demo_200step_safety_rollout.json",
            "--task_instruction",
            "Grasp the pen.",
            "--target_name",
            "pen",
            "--scene_name",
            "pen_act_10s_with_vlm_metadata_fps5_check",
            "--vlm_backend",
            "mock",
            "--vlm_config",
            "configs/so101_lab/vlm/scene_observer_v1.json",
            "--camera_role",
            "overhead",
            "--camera_config",
            "results/camera_config.json",
            "--scene_capture_mode",
            "placeholder",
            "--vlm_dry_run",
            "true",
            "--dry_run",
            "false",
            "--execute_rollout",
            "false",
            "--fps_override",
            "5",
            "--episode_time_s_override",
            "10",
            "--output_root",
            str(output_root),
        ]
    )

    assert exit_code == 0
    run_dirs = sorted(output_root.iterdir())
    assert run_dirs
    metadata = json.loads((run_dirs[-1] / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["fps_override"] == 5
    assert metadata["episode_time_s_override"] == 10
    assert metadata["execute_rollout"] is False
    assert metadata["rollout_executed"] is False
    assert metadata["rollout_skip_reason"] == "execute_rollout is false"
    assert metadata["requested_vlm_model"] == "llava"
    assert metadata["resolved_vlm_model"] == "llava"
    assert metadata["vlm_model_normalized"] is False
    assert "--fps=5" in metadata["rollout_command_argv"]
    assert "--dataset.episode_time_s=10" in metadata["rollout_command_argv"]
    assert "--policy.type=act" in metadata["rollout_command_argv"]
    assert "--policy.pretrained_path=results/so101_lab/act_train/object_target_grasp_v1_10demo_act_200step_run/checkpoints/000200/pretrained_model" in metadata["rollout_command_argv"]
    assert "--robot.id=so101_follower" in metadata["rollout_command_argv"]
    assert "--dataset.repo_id=k-uryu/rollout_so101_object_target_grasp_v1_10demo_act_200step_safety" in metadata["rollout_command_argv"]


def test_phase10_target_condition_utilities_and_metadata(tmp_path, monkeypatch):
    assert target_name_to_one_hot("pen") == [1.0, 0.0]
    assert target_name_to_one_hot("white_box") == [0.0, 1.0]
    with pytest.raises(ValueError):
        target_name_to_one_hot("cube")

    adapted = attach_target_condition_to_observation(
        {
            "observation": {
                "state": [0.1, 0.2],
                "environment_state": [0.1, 0.2],
            }
        },
        "pen",
    )
    assert adapted["observation"]["target_condition"] == [1.0, 0.0]
    assert adapted["target_condition"] == [1.0, 0.0]

    output_root = tmp_path / "vlm_rollout_metadata"

    def fake_scene_observer(*, scene_image_path, scene_observer_dir, task_instruction, target_name, vlm_backend, vlm_config, vlm_dry_run):
        del scene_image_path, task_instruction, target_name, vlm_backend, vlm_config, vlm_dry_run
        scene_observer_dir.mkdir(parents=True, exist_ok=True)
        observation_path = scene_observer_dir / "scene_observation_20260622_000010" / "scene_observation.json"
        observation_path.parent.mkdir(parents=True, exist_ok=True)
        observation_path.write_text(
            json.dumps(
                {
                    "target_visible": True,
                    "target_location": "front center",
                    "confidence": 0.82,
                    "validation": {"valid": True},
                    "vlm_scene_observation": {
                        "target_name": "pen",
                        "target_visible": True,
                        "target_location": "front center",
                        "confidence": 0.82,
                        "validation": {"valid": True},
                    },
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return observation_path

    def fake_rollout_command_candidate(command_argv):
        del command_argv
        return 0, "rollout stdout", "rollout stderr"

    monkeypatch.setattr(run_so101_act_rollout_with_vlm_metadata_module, "_run_scene_observer", fake_scene_observer)
    monkeypatch.setattr(run_so101_act_rollout_with_vlm_metadata_module, "_run_rollout_command_candidate", fake_rollout_command_candidate)

    exit_code = run_so101_act_rollout_with_vlm_metadata_module.run_so101_act_rollout_with_vlm_metadata(
        [
            "--rollout_config",
            "configs/so101_lab/rollout/act_object_target_grasp_v1_10demo_200step_safety_rollout.json",
            "--task_instruction",
            "Grasp the pen.",
            "--target_name",
            "pen",
            "--scene_name",
            "phase10_target_condition_metadata",
            "--vlm_backend",
            "mock",
            "--vlm_config",
            "configs/so101_lab/vlm/scene_observer_v1.json",
            "--camera_role",
            "overhead",
            "--camera_config",
            "results/camera_config.json",
            "--scene_capture_mode",
            "placeholder",
            "--vlm_dry_run",
            "true",
            "--dry_run",
            "false",
            "--execute_rollout",
            "true",
            "--output_root",
            str(output_root),
        ]
    )

    assert exit_code == 0
    run_dirs = sorted(output_root.iterdir())
    assert run_dirs
    metadata = json.loads((run_dirs[-1] / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["vlm_affects_policy_input"] is True
    assert metadata["vlm_affects_action_directly"] is False
    assert metadata["target_condition_source"] == "vlm_scene_observation.target_name"
    assert metadata["target_condition"] == [1.0, 0.0]
    assert metadata["target_condition_names"] == TARGET_NAMES
    assert metadata["target_condition_resolved"] is True
    assert metadata["target_condition_error"] == ""


def test_phase10_target_condition_configs_and_readme():
    config_path = Path("configs/so101_lab/target_condition/target_names_v1.json")
    template_path = Path("configs/so101_lab/target_condition/episode_target_map_template.json")
    episode_map_path = Path("configs/so101_lab/target_condition/episode_target_map_v1.json")
    assert config_path.exists()
    assert template_path.exists()
    assert episode_map_path.exists()

    config_payload = json.loads(config_path.read_text(encoding="utf-8"))
    template_payload = json.loads(template_path.read_text(encoding="utf-8"))
    episode_map_payload = json.loads(episode_map_path.read_text(encoding="utf-8"))
    assert config_payload["target_names"] == ["pen", "white_box"]
    assert template_payload["dataset_root"] == "results/lerobot_datasets/so101-object-target-grasp-v1-10demo-merged"
    assert "Do not guess episode labels" in template_payload["note"]
    assert episode_map_payload["dataset_root"] == "results/lerobot_datasets/so101-object-target-grasp-v1-10demo-merged"
    assert episode_map_payload["target_names"] == ["pen", "white_box"]
    assert set(episode_map_payload["episode_targets"].keys()) == {str(i) for i in range(10)}
    assert "Phase 10" in Path("results/so101_lab/vlm/README.md").read_text(encoding="utf-8")


def test_phase11_inspect_so101_dataset_episode_targets_builds_report(tmp_path):
    assert Path("scripts/inspect_so101_dataset_episode_targets.py").exists()
    output_dir = tmp_path / "target_condition"

    summary, json_path, md_path = inspect_so101_dataset_episode_targets_module.inspect_so101_dataset_episode_targets(
        dataset_root="results/lerobot_datasets/so101-object-target-grasp-v1-10demo-merged",
        output_dir=output_dir,
    )

    assert json_path.exists()
    assert md_path.exists()
    assert summary["dataset_root"] == "results/lerobot_datasets/so101-object-target-grasp-v1-10demo-merged"
    assert summary["num_episodes"] == 10
    assert summary["candidate_target_counts"] == {"pen": 5, "white_box": 5}
    assert summary["all_labels_resolved"] is True
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    rows = payload["rows"]
    assert rows[1]["candidate_target"] == "white_box"
    assert rows[1]["needs_manual_label"] is False
    assert "task" in payload["summary"]["task_fields"]


def test_phase11_build_target_conditioned_dataset_adds_feature_and_preserves_source(tmp_path):
    assert Path("scripts/build_so101_target_conditioned_dataset.py").exists()
    source_root = tmp_path / "source_dataset"
    target_root = tmp_path / "target_dataset"
    source_root.mkdir(parents=True)
    (source_root / "data" / "chunk-000").mkdir(parents=True)
    (source_root / "meta").mkdir(parents=True)

    pq.write_table(
        pa.table(
            {
                "action": [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]],
                "observation.state": [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
                "observation.environment_state": [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
                "timestamp": [0.0, 0.1, 1.0],
                "frame_index": [0, 1, 0],
                "episode_index": [0, 0, 1],
                "index": [0, 1, 2],
                "task_index": [0, 0, 1],
            }
        ),
        source_root / "data" / "chunk-000" / "file-000.parquet",
    )
    (source_root / "meta" / "info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v3.0",
                "fps": 30,
                "features": {
                    "action": {"dtype": "float32", "shape": [2], "names": ["a", "b"]},
                    "observation.state": {"dtype": "float32", "shape": [2], "names": ["a", "b"]},
                    "observation.environment_state": {"dtype": "float32", "shape": [2], "names": ["a", "b"]},
                },
                "total_episodes": 2,
                "total_frames": 3,
                "robot_type": "so_follower",
                "repo_id": "dummy/source",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (source_root / "meta" / "stats.json").write_text(
        json.dumps(
            {
                "action": {"count": [3]},
                "observation.state": {"count": [3]},
                "observation.environment_state": {"count": [3]},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    pq.write_table(
        pa.table({"task_index": [0, 1], "task": ["grasp the pen", "grasp the white box"]}),
        source_root / "meta" / "tasks.parquet",
    )
    (source_root / "README.md").write_text("source dataset\n", encoding="utf-8")

    target_names_config = tmp_path / "target_names_v1.json"
    target_names_config.write_text(
        json.dumps(
            {
                "config_name": "target_names_v1",
                "target_names": ["pen", "white_box"],
                "target_condition_vectors": {
                    "pen": [1.0, 0.0],
                    "white_box": [0.0, 1.0],
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    episode_map = tmp_path / "episode_target_map_v1.json"
    episode_map.write_text(
        json.dumps(
            {
                "dataset_root": str(source_root),
                "target_names": ["pen", "white_box"],
                "episode_targets": {"0": "pen", "1": "white_box"},
                "label_source": "manual_or_metadata",
                "note": "Checked before building target-conditioned dataset.",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    summary, json_path, md_path = build_so101_target_conditioned_dataset_module.build_so101_target_conditioned_dataset(
        source_dataset_root=source_root,
        target_dataset_root=target_root,
        episode_target_map=episode_map,
        target_names_config=target_names_config,
        output_dir=tmp_path / "summary",
    )

    assert json_path.exists()
    assert md_path.exists()
    assert summary["training_run"] is False
    assert summary["hub_push"] is False
    assert summary["source_dataset_unchanged"] is True
    assert (target_root / "README.md").exists()
    assert (target_root / "meta" / "info.json").exists()
    assert (target_root / "meta" / "stats.json").exists()
    source_table = pq.read_table(source_root / "data" / "chunk-000" / "file-000.parquet")
    target_table = pq.read_table(target_root / "data" / "chunk-000" / "file-000.parquet")
    assert "observation.target_condition" not in source_table.schema.names
    assert "observation.target_condition" in target_table.schema.names
    assert target_table.column("observation.target_condition").to_pylist()[0] == [1.0, 0.0]
    assert target_table.column("observation.target_condition").to_pylist()[2] == [0.0, 1.0]


def test_phase11_build_target_conditioned_dataset_rejects_unknown_target(tmp_path):
    source_root = tmp_path / "source_dataset"
    target_root = tmp_path / "target_dataset"
    source_root.mkdir(parents=True)
    (source_root / "data" / "chunk-000").mkdir(parents=True)
    (source_root / "meta").mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "action": [[0.0, 0.0]],
                "observation.state": [[0.1, 0.2]],
                "observation.environment_state": [[0.1, 0.2]],
                "timestamp": [0.0],
                "frame_index": [0],
                "episode_index": [0],
                "index": [0],
                "task_index": [0],
            }
        ),
        source_root / "data" / "chunk-000" / "file-000.parquet",
    )
    (source_root / "meta" / "info.json").write_text(
        json.dumps({"features": {}, "total_episodes": 1, "total_frames": 1}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (source_root / "meta" / "stats.json").write_text("{}", encoding="utf-8")
    pq.write_table(pa.table({"task_index": [0], "task": ["grasp the pen"]}), source_root / "meta" / "tasks.parquet")
    target_names_config = tmp_path / "target_names_v1.json"
    target_names_config.write_text(Path("configs/so101_lab/target_condition/target_names_v1.json").read_text(encoding="utf-8"), encoding="utf-8")
    bad_map = tmp_path / "episode_target_map_v1.json"
    bad_map.write_text(
        json.dumps(
            {
                "dataset_root": str(source_root),
                "target_names": ["pen", "white_box"],
                "episode_targets": {"0": "cube"},
                "label_source": "manual_or_metadata",
                "note": "invalid",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        build_so101_target_conditioned_dataset_module.build_so101_target_conditioned_dataset(
            source_dataset_root=source_root,
            target_dataset_root=target_root,
            episode_target_map=bad_map,
            target_names_config=target_names_config,
            output_dir=tmp_path / "summary",
        )

    source_table = pq.read_table(source_root / "data" / "chunk-000" / "file-000.parquet")
    assert "observation.target_condition" not in source_table.schema.names


def test_phase12_training_config_and_check_script_are_generated(tmp_path):
    config_path = Path("configs/so101_lab/train/act_target_conditioned_object_target_grasp_v1_10demo_200step.json")
    check_script = Path("scripts/check_so101_target_conditioned_act_training_config.py")
    assert config_path.exists()
    assert check_script.exists()

    config_payload = json.loads(config_path.read_text(encoding="utf-8"))
    assert config_payload["dataset_root"] == "results/lerobot_datasets/so101-object-target-grasp-v1-10demo-target-conditioned"
    assert config_payload["training_output_dir"] == "results/so101_lab/act_train/object_target_grasp_v1_10demo_target_conditioned_act_200step_run"
    assert config_payload["policy_input_features"]["observation.target_condition"]["shape"] == [2]
    assert config_payload["policy_input_features"]["observation.state"]["shape"] == [6]
    assert config_payload["policy_input_features"]["observation.environment_state"]["shape"] == [6]
    assert config_payload["policy_output_features"]["action"]["shape"] == [6]
    assert config_payload["training"]["steps"] == 200
    assert config_payload["training"]["hub_push"] is False
    assert "eraser" in config_payload["note"]

    assert "Phase 12" in Path("results/so101_lab/vlm/README.md").read_text(encoding="utf-8")

    output_dir = tmp_path / "target_condition"
    summary, json_path, md_path = check_so101_target_conditioned_act_training_config_module.check_so101_target_conditioned_act_training_config(
        dataset_root="results/lerobot_datasets/so101-object-target-grasp-v1-10demo-target-conditioned",
        train_config=config_path,
        output_dir=output_dir,
    )
    assert json_path.exists()
    assert md_path.exists()
    assert summary["feature_check_passed"] is True
    assert summary["target_condition_feature_shape"] == [2]
    assert summary["action_shape"] == [6]
    assert summary["observation_state_shape"] == [6]
    assert summary["observation_environment_state_shape"] == [6]
    assert summary["training_output_path_distinct_from_state_only"] is True
    assert summary["training_output_dir"].endswith("object_target_grasp_v1_10demo_target_conditioned_act_200step_run")
    assert summary["target_condition_value_check_passed"] is True
    assert summary["blocking_issues"] == []
    assert summary["label_normalization_note"].startswith("task text may mention eraser")


def test_phase12_training_config_check_rejects_bad_target_condition_shape(tmp_path):
    source_root = tmp_path / "target_conditioned_dataset"
    (source_root / "meta").mkdir(parents=True)
    (source_root / "data" / "chunk-000").mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "action": [[0.0, 0.0]],
                "observation.state": [[0.1, 0.2]],
                "observation.environment_state": [[0.1, 0.2]],
                "observation.target_condition": [[1.0, 0.0]],
                "timestamp": [0.0],
                "frame_index": [0],
                "episode_index": [0],
                "index": [0],
                "task_index": [0],
            }
        ),
        source_root / "data" / "chunk-000" / "file-000.parquet",
    )
    (source_root / "meta" / "info.json").write_text(
        json.dumps(
            {
                "features": {
                    "action": {"dtype": "float32", "shape": [6]},
                    "observation.state": {"dtype": "float32", "shape": [6]},
                    "observation.environment_state": {"dtype": "float32", "shape": [6]},
                    "observation.target_condition": {"dtype": "float32", "shape": [3]},
                }
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (source_root / "meta" / "stats.json").write_text("{}", encoding="utf-8")
    target_names_config = Path("configs/so101_lab/target_condition/target_names_v1.json")
    train_config = tmp_path / "bad_train_config.json"
    train_config.write_text(
        json.dumps(
            {
                "training_output_dir": "results/so101_lab/act_train/object_target_grasp_v1_10demo_target_conditioned_act_200step_run",
                "policy_input_features": {
                    "observation.state": {"type": "STATE", "shape": [6]},
                    "observation.environment_state": {"type": "ENV", "shape": [6]},
                    "observation.target_condition": {"type": "ENV", "shape": [3]},
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    summary, _, _ = check_so101_target_conditioned_act_training_config_module.check_so101_target_conditioned_act_training_config(
        dataset_root=source_root,
        train_config=train_config,
        output_dir=tmp_path / "check",
    )
    assert summary["feature_check_passed"] is False
    assert any("shape is not [2]" in issue for issue in summary["blocking_issues"])
    assert summary["training_output_path_distinct_from_state_only"] is True


def test_phase13_target_conditioned_training_summary_is_recorded():
    script_path = Path("scripts/summarize_so101_target_conditioned_act_training_run.py")
    summary_json_path = Path(
        "results/so101_lab/act_train/object_target_grasp_v1_10demo_target_conditioned_act_200step_run/target_conditioned_training_summary.json"
    )
    summary_md_path = Path(
        "results/so101_lab/act_train/object_target_grasp_v1_10demo_target_conditioned_act_200step_run/target_conditioned_training_summary.md"
    )
    readme_text = Path("results/so101_lab/vlm/README.md").read_text(encoding="utf-8")
    payload = json.loads(summary_json_path.read_text(encoding="utf-8"))

    assert script_path.exists()
    assert summary_json_path.exists()
    assert summary_md_path.exists()
    assert payload["training_run"] is True
    assert payload["dataset_root"] == "results/lerobot_datasets/so101-object-target-grasp-v1-10demo-target-conditioned"
    assert payload["train_config"].endswith("configs/so101_lab/train/act_target_conditioned_object_target_grasp_v1_10demo_200step.json")
    assert payload["output_dir"].endswith("results/so101_lab/act_train/object_target_grasp_v1_10demo_target_conditioned_act_200step_run")
    assert payload["max_steps"] == 200
    assert payload["checkpoint_path"].endswith("results/so101_lab/act_train/object_target_grasp_v1_10demo_target_conditioned_act_200step_run/checkpoints/000200/pretrained_model")
    assert payload["input_features"]["observation.target_condition"]["shape"] == [2]
    assert payload["output_features"]["action"]["shape"] == [6]
    assert payload["uses_target_condition"] is True
    assert payload["target_condition_shape"] == [2]
    assert payload["state_only_checkpoint_modified"] is False
    assert payload["hub_push"] is False
    assert payload["robot_used"] is False
    assert payload["device"] == "cpu"
    assert payload["batch_size"] == 8
    assert payload["num_workers"] == 0
    assert "Phase 13" in readme_text


def test_phase13_target_conditioned_training_summary_generator_builds_fake_run(tmp_path):
    run_dir = tmp_path / "target_conditioned_act_200step_run"
    checkpoint_dir = run_dir / "checkpoints" / "000200" / "pretrained_model"
    checkpoint_dir.mkdir(parents=True)
    checkpoint_train_config = {
        "dataset": {"root": "results/lerobot_datasets/so101-object-target-grasp-v1-10demo-target-conditioned"},
        "policy": {
            "device": "cpu",
            "input_features": {
                "observation.state": {"type": "STATE", "shape": [6]},
                "observation.environment_state": {"type": "ENV", "shape": [6]},
                "observation.target_condition": {"type": "ENV", "shape": [2]},
            },
            "output_features": {"action": {"type": "ACTION", "shape": [6]}},
        },
        "steps": 200,
        "batch_size": 8,
        "num_workers": 0,
    }
    (checkpoint_dir / "train_config.json").write_text(json.dumps(checkpoint_train_config), encoding="utf-8")

    summary, json_path, md_path = summarize_so101_target_conditioned_act_training_run_module.summarize_so101_target_conditioned_act_training_run(
        run_dir=run_dir,
        train_config=Path("configs/so101_lab/train/act_target_conditioned_object_target_grasp_v1_10demo_200step.json"),
    )

    assert json_path.exists()
    assert md_path.exists()
    assert summary["training_run"] is True
    assert summary["uses_target_condition"] is True
    assert summary["target_condition_shape"] == [2]
    assert summary["state_only_checkpoint_modified"] is False
    assert summary["checkpoint_path"].endswith("checkpoints/000200/pretrained_model")
    assert summary["batch_size"] == 8
    assert summary["num_workers"] == 0


def test_phase14_target_conditioned_rollout_config_and_checkpoint_check(tmp_path, monkeypatch):
    config_path = Path("configs/so101_lab/rollout/act_target_conditioned_object_target_grasp_v1_10demo_200step_safety_rollout.json")
    checkpoint_path = Path("results/so101_lab/act_train/object_target_grasp_v1_10demo_target_conditioned_act_200step_run/checkpoints/000200/pretrained_model")
    script_path = Path("scripts/check_so101_target_conditioned_act_checkpoint.py")

    assert config_path.exists()
    assert script_path.exists()

    config_payload = json.loads(config_path.read_text(encoding="utf-8"))
    assert config_payload["checkpoint_path"] == str(checkpoint_path)
    assert config_payload["policy"]["type"] == "act"
    assert config_payload["policy"]["input_features"]["observation.target_condition"]["shape"] == [2]
    assert config_payload["policy"]["output_features"]["action"]["shape"] == [6]

    resolved_payload = build_so101_act_policy_safety_rollout_payload(
        config_path=config_path,
        timestamp="20260622_130000",
    )
    assert "--policy.pretrained_path=" in resolved_payload["command_candidate"]
    assert checkpoint_path.as_posix() in resolved_payload["command_candidate"]
    assert "--policy.input_features=" in resolved_payload["command_candidate"]
    assert "observation.target_condition" in resolved_payload["command_candidate"]
    assert "--policy.output_features=" in resolved_payload["command_candidate"]
    assert "--dataset.repo_id=k-uryu/rollout_so101_object_target_grasp_v1_10demo_target_conditioned_act_200step_safety" in resolved_payload["command_candidate"]

    output_dir = tmp_path / "target_condition"
    summary, json_path, md_path = check_so101_target_conditioned_act_checkpoint_module.generate_so101_target_conditioned_act_checkpoint_check(
        checkpoint_path=checkpoint_path,
        rollout_config=config_path,
        output_dir=output_dir,
    )
    assert json_path.exists()
    assert md_path.exists()
    assert summary["checkpoint_path"] == str(checkpoint_path)
    assert summary["policy_loaded"] is True
    assert summary["uses_target_condition"] is True
    assert summary["target_condition_shape"] == [2]
    assert summary["action_shape"] == [6]
    assert summary["robot_used"] is False
    assert summary["rollout_executed"] is False
    assert summary["hub_push"] is False
    assert summary["state_only_checkpoint_modified"] is False
    assert summary["dummy_inference_status"] == "success"
    assert summary["check_passed"] is True


def test_phase14_vlm_metadata_dry_run_records_target_condition_policy_flags(tmp_path, monkeypatch):
    output_root = tmp_path / "vlm_rollout_metadata"

    def fake_scene_observer(*, scene_image_path, scene_observer_dir, task_instruction, target_name, vlm_backend, vlm_config, vlm_dry_run):
        del scene_image_path, task_instruction, target_name, vlm_backend, vlm_config, vlm_dry_run
        scene_observer_dir.mkdir(parents=True, exist_ok=True)
        observation_path = scene_observer_dir / "scene_observation_20260622_130001" / "scene_observation.json"
        observation_path.parent.mkdir(parents=True, exist_ok=True)
        observation_path.write_text(
            json.dumps(
                {
                    "target_visible": True,
                    "target_location": "front center",
                    "confidence": 0.82,
                    "validation": {"valid": True},
                    "target_name": "pen",
                    "requested_vlm_model": "llava:latest",
                    "resolved_vlm_model": "llava:latest",
                    "vlm_model_normalized": False,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return observation_path

    def fake_rollout_command_candidate(command_argv):
        raise AssertionError("rollout command should not run during dry_run")

    monkeypatch.setattr(run_so101_act_rollout_with_vlm_metadata_module, "_run_scene_observer", fake_scene_observer)
    monkeypatch.setattr(run_so101_act_rollout_with_vlm_metadata_module, "_run_rollout_command_candidate", fake_rollout_command_candidate)

    exit_code = run_so101_act_rollout_with_vlm_metadata_module.run_so101_act_rollout_with_vlm_metadata(
        [
            "--rollout_config",
            "configs/so101_lab/rollout/act_target_conditioned_object_target_grasp_v1_10demo_200step_safety_rollout.json",
            "--task_instruction",
            "Grasp the pen.",
            "--target_name",
            "pen",
            "--scene_name",
            "phase14_target_conditioned_act_dry_metadata_check",
            "--vlm_backend",
            "mock",
            "--vlm_config",
            "configs/so101_lab/vlm/scene_observer_v1.json",
            "--camera_role",
            "overhead",
            "--camera_config",
            "results/camera_config.json",
            "--scene_capture_mode",
            "placeholder",
            "--vlm_dry_run",
            "true",
            "--dry_run",
            "true",
            "--execute_rollout",
            "true",
            "--enable_vlm_safety_gate",
            "true",
            "--require_target_visible",
            "true",
            "--require_validation_valid",
            "true",
            "--min_vlm_confidence",
            "0.5",
            "--output_root",
            str(output_root),
        ]
    )

    assert exit_code == 0
    run_dirs = sorted(output_root.iterdir())
    assert run_dirs
    metadata = json.loads((run_dirs[-1] / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["vlm_affects_policy_input"] is True
    assert metadata["vlm_affects_action_directly"] is False
    assert metadata["policy_expects_target_condition"] is True
    assert metadata["pass_target_condition_to_policy"] is False
    assert metadata["target_condition_passed_to_policy_input"] is False
    assert metadata["target_condition_missing_for_policy"] is True
    assert metadata["target_condition"] == [1.0, 0.0]
    assert metadata["target_condition_resolved"] is True
    assert metadata["rollout_executed"] is False
    assert metadata["rollout_skip_reason"] == "dry_run is true"
    assert metadata["execute_rollout"] is True
    assert metadata["dry_run"] is True
    assert "--policy.pretrained_path=results/so101_lab/act_train/object_target_grasp_v1_10demo_target_conditioned_act_200step_run/checkpoints/000200/pretrained_model" in metadata["rollout_command_argv"]
    assert any(arg.startswith("--policy.input_features=") and "observation.target_condition" in arg for arg in metadata["rollout_command_argv"])
    assert any(arg.startswith("--policy.output_features=") and '"action"' in arg for arg in metadata["rollout_command_argv"])
    assert metadata["requested_vlm_model"] == "llava:latest"
    assert metadata["resolved_vlm_model"] == "llava:latest"
    assert metadata["vlm_model_normalized"] is False
    assert "Phase 14" in Path("results/so101_lab/vlm/README.md").read_text(encoding="utf-8")


def test_phase15_vlm_metadata_pass_target_condition_flag_marks_policy_input(tmp_path, monkeypatch):
    output_root = tmp_path / "vlm_rollout_metadata"

    def fake_scene_observer(*, scene_image_path, scene_observer_dir, task_instruction, target_name, vlm_backend, vlm_config, vlm_dry_run):
        del scene_image_path, task_instruction, target_name, vlm_backend, vlm_config, vlm_dry_run
        scene_observer_dir.mkdir(parents=True, exist_ok=True)
        observation_path = scene_observer_dir / "scene_observation_20260622_130101" / "scene_observation.json"
        observation_path.parent.mkdir(parents=True, exist_ok=True)
        observation_path.write_text(
            json.dumps(
                {
                    "target_visible": True,
                    "target_location": "front center",
                    "confidence": 0.82,
                    "validation": {"valid": True},
                    "target_name": "pen",
                    "requested_vlm_model": "llava:latest",
                    "resolved_vlm_model": "llava:latest",
                    "vlm_model_normalized": False,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return observation_path

    monkeypatch.setattr(run_so101_act_rollout_with_vlm_metadata_module, "_run_scene_observer", fake_scene_observer)

    exit_code = run_so101_act_rollout_with_vlm_metadata_module.run_so101_act_rollout_with_vlm_metadata(
        [
            "--rollout_config",
            "configs/so101_lab/rollout/act_target_conditioned_object_target_grasp_v1_10demo_200step_safety_rollout.json",
            "--task_instruction",
            "Grasp the pen.",
            "--target_name",
            "pen",
            "--scene_name",
            "phase15_target_conditioned_act_dry_metadata_check",
            "--vlm_backend",
            "mock",
            "--vlm_config",
            "configs/so101_lab/vlm/scene_observer_v1.json",
            "--camera_role",
            "overhead",
            "--camera_config",
            "results/camera_config.json",
            "--scene_capture_mode",
            "placeholder",
            "--vlm_dry_run",
            "true",
            "--dry_run",
            "true",
            "--execute_rollout",
            "true",
            "--pass_target_condition_to_policy",
            "true",
            "--output_root",
            str(output_root),
        ]
    )

    assert exit_code == 0
    run_dirs = sorted(output_root.iterdir())
    assert run_dirs
    metadata = json.loads((run_dirs[-1] / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["vlm_affects_policy_input"] is True
    assert metadata["vlm_affects_action_directly"] is False
    assert metadata["pass_target_condition_to_policy"] is True
    assert metadata["policy_expects_target_condition"] is True
    assert metadata["target_condition_passed_to_policy_input"] is True
    assert metadata["target_condition_missing_for_policy"] is False
    assert metadata["target_condition"] == [1.0, 0.0]
    assert metadata["policy_input_target_condition"] == [1.0, 0.0]
    assert metadata["target_condition_resolved"] is True
    assert metadata["dry_run"] is True
    assert metadata["execute_rollout"] is True
    assert metadata["rollout_wall_timeout_s"] == 40.0
    assert metadata["metadata_write_completed"] is True
    assert "Phase 15" in Path("results/so101_lab/vlm/README.md").read_text(encoding="utf-8")


def test_phase15_target_conditioned_policy_input_helper_adds_target_condition():
    observation = {"observation": {"state": [0.0] * 6, "environment_state": [0.0] * 6}}
    adapted = prepare_target_conditioned_observation_for_policy(observation, "white_box")

    assert adapted["observation"]["target_condition"] == [0.0, 1.0]
    assert adapted["target_condition"] == [0.0, 1.0]
    assert adapted["target_condition_name"] == "white_box"


def test_phase15_vlm_target_condition_to_policy_input_check_script_and_summary(tmp_path):
    script_path = Path("scripts/check_so101_vlm_target_condition_to_policy_input.py")
    checkpoint_path = Path("results/so101_lab/act_train/object_target_grasp_v1_10demo_target_conditioned_act_200step_run/checkpoints/000200/pretrained_model")

    assert script_path.exists()

    summary, json_path, md_path = check_so101_vlm_target_condition_to_policy_input_module.check_so101_vlm_target_condition_to_policy_input(
        checkpoint_path=checkpoint_path,
        target_name="pen",
        output_dir=tmp_path / "target_condition",
    )
    assert json_path.exists()
    assert md_path.exists()
    assert summary["policy_loaded"] is True
    assert summary["policy_expects_target_condition"] is True
    assert summary["target_condition_passed_to_policy_input"] is True
    assert summary["dummy_inference_succeeded"] is True
    assert summary["action_shape"] == [6]
    assert summary["vlm_affects_policy_input"] is True
    assert summary["vlm_affects_action_directly"] is False
    assert summary["robot_used"] is False
    assert summary["rollout_executed"] is False
    assert summary["hub_push"] is False
    assert summary["training_run"] is False
    assert summary["check_passed"] is True
    assert summary["target_condition"] == [1.0, 0.0]
    assert "state-only" in Path("results/so101_lab/vlm/README.md").read_text(encoding="utf-8")


def test_phase17_rollout_wall_timeout_default_uses_episode_time_margin():
    assert run_so101_act_rollout_with_vlm_metadata_module._resolve_rollout_wall_timeout_s(
        requested_timeout_s=None,
        episode_time_s=10.0,
    ) == 40.0
    assert run_so101_act_rollout_with_vlm_metadata_module._resolve_rollout_wall_timeout_s(
        requested_timeout_s=25.0,
        episode_time_s=10.0,
    ) == 25.0
    assert run_so101_act_rollout_with_vlm_metadata_module._resolve_rollout_wall_timeout_s(
        requested_timeout_s=None,
        episode_time_s=None,
    ) == 60.0


def test_phase17_rollout_command_candidate_handles_timeout_and_keyboard_interrupt(monkeypatch):
    class FakeTimeoutProcess:
        def __init__(self):
            self.calls = 0
            self.terminated = False
            self.killed = False
            self.returncode = None

        def communicate(self, timeout=None):
            self.calls += 1
            if self.calls == 1:
                raise subprocess.TimeoutExpired(cmd=["./.venv/bin/lerobot-rollout"], timeout=timeout)
            return ("timeout stdout", "timeout stderr")

        def poll(self):
            return None if not self.terminated and not self.killed else 1

        def terminate(self):
            self.terminated = True

        def kill(self):
            self.killed = True

        def wait(self, timeout=None):
            timeout_value = timeout
            if self.killed:
                self.returncode = -9
                return self.returncode
            raise subprocess.TimeoutExpired(cmd=["./.venv/bin/lerobot-rollout"], timeout=timeout_value)

    fake_timeout_process = FakeTimeoutProcess()
    monkeypatch.setattr(run_so101_act_rollout_with_vlm_metadata_module.subprocess, "Popen", lambda *args, **kwargs: fake_timeout_process)
    timeout_result = run_so101_act_rollout_with_vlm_metadata_module._run_rollout_command_candidate(["./.venv/bin/lerobot-rollout"], timeout_s=1.0)
    assert timeout_result["timed_out"] is True
    assert timeout_result["interrupted"] is False
    assert timeout_result["process_terminated"] is True
    assert timeout_result["process_killed"] is True
    assert timeout_result["stdout"] == "timeout stdout"
    assert timeout_result["stderr"] == "timeout stderr"

    class FakeInterruptProcess:
        def __init__(self):
            self.calls = 0
            self.terminated = False
            self.killed = False
            self.returncode = None

        def communicate(self, timeout=None):
            self.calls += 1
            if self.calls == 1:
                raise KeyboardInterrupt()
            return ("interrupt stdout", "interrupt stderr")

        def poll(self):
            return None if not self.terminated and not self.killed else 1

        def terminate(self):
            self.terminated = True

        def kill(self):
            self.killed = True

        def wait(self, timeout=None):
            timeout_value = timeout
            if self.killed:
                self.returncode = -9
                return self.returncode
            raise subprocess.TimeoutExpired(cmd=["./.venv/bin/lerobot-rollout"], timeout=timeout_value)

    fake_interrupt_process = FakeInterruptProcess()
    monkeypatch.setattr(run_so101_act_rollout_with_vlm_metadata_module.subprocess, "Popen", lambda *args, **kwargs: fake_interrupt_process)
    interrupt_result = run_so101_act_rollout_with_vlm_metadata_module._run_rollout_command_candidate(["./.venv/bin/lerobot-rollout"], timeout_s=1.0)
    assert interrupt_result["timed_out"] is False
    assert interrupt_result["interrupted"] is True
    assert interrupt_result["process_terminated"] is True
    assert interrupt_result["process_killed"] is True
    assert interrupt_result["stdout"] == "interrupt stdout"
    assert interrupt_result["stderr"] == "interrupt stderr"


def test_phase17_vlm_rollout_metadata_records_timeout_and_interrupt_flags(tmp_path, monkeypatch):
    output_root = tmp_path / "vlm_rollout_metadata"

    def fake_scene_observer(*, scene_image_path, scene_observer_dir, task_instruction, target_name, vlm_backend, vlm_config, vlm_dry_run):
        del scene_image_path, task_instruction, target_name, vlm_backend, vlm_config, vlm_dry_run
        scene_observer_dir.mkdir(parents=True, exist_ok=True)
        observation_path = scene_observer_dir / "scene_observation_20260623_134611" / "scene_observation.json"
        observation_path.parent.mkdir(parents=True, exist_ok=True)
        observation_path.write_text(
            json.dumps(
                {
                    "target_visible": True,
                    "target_location": "front center",
                    "confidence": 0.82,
                    "validation": {"valid": True},
                    "target_name": "pen",
                    "requested_vlm_model": "llava:latest",
                    "resolved_vlm_model": "llava:latest",
                    "vlm_model_normalized": False,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return observation_path

    monkeypatch.setattr(run_so101_act_rollout_with_vlm_metadata_module, "_run_scene_observer", fake_scene_observer)

    def fake_timeout_result(command_argv, *, timeout_s):
        del command_argv, timeout_s
        return {
            "returncode": None,
            "stdout": "partial stdout",
            "stderr": "partial stderr",
            "timed_out": True,
            "interrupted": False,
            "exception_type": "TimeoutExpired",
            "exception_message": "timed out",
            "process_terminated": True,
            "process_killed": True,
        }

    monkeypatch.setattr(run_so101_act_rollout_with_vlm_metadata_module, "_run_rollout_command_candidate", fake_timeout_result)
    exit_code = run_so101_act_rollout_with_vlm_metadata_module.run_so101_act_rollout_with_vlm_metadata(
        [
            "--rollout_config",
            "configs/so101_lab/rollout/act_target_conditioned_object_target_grasp_v1_10demo_200step_safety_rollout.json",
            "--task_instruction",
            "Grasp the pen.",
            "--target_name",
            "pen",
            "--scene_name",
            "phase17_timeout_check",
            "--vlm_backend",
            "mock",
            "--vlm_config",
            "configs/so101_lab/vlm/scene_observer_v1.json",
            "--camera_role",
            "overhead",
            "--camera_config",
            "results/camera_config.json",
            "--scene_capture_mode",
            "placeholder",
            "--vlm_dry_run",
            "true",
            "--dry_run",
            "false",
            "--execute_rollout",
            "true",
            "--output_root",
            str(output_root),
        ]
    )
    assert exit_code == 0
    run_dirs = sorted(output_root.iterdir())
    metadata = json.loads((run_dirs[-1] / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["rollout_timed_out"] is True
    assert metadata["rollout_interrupted"] is False
    assert metadata["rollout_exception_type"] == "TimeoutExpired"
    assert metadata["rollout_process_terminated"] is True
    assert metadata["rollout_process_killed"] is True
    assert metadata["metadata_write_completed"] is True
    assert Path(metadata["rollout_stdout_path"]).exists()
    assert Path(metadata["rollout_stderr_path"]).exists()
    assert "partial stdout" in Path(metadata["rollout_stdout_path"]).read_text(encoding="utf-8")
    assert "Phase 17.1" in Path("results/so101_lab/vlm/README.md").read_text(encoding="utf-8")

    output_root_interrupt = tmp_path / "vlm_rollout_metadata_interrupt"

    def fake_interrupt_result(command_argv, *, timeout_s):
        del command_argv, timeout_s
        return {
            "returncode": None,
            "stdout": "interrupt stdout",
            "stderr": "interrupt stderr",
            "timed_out": False,
            "interrupted": True,
            "exception_type": "KeyboardInterrupt",
            "exception_message": "Interrupted by user",
            "process_terminated": True,
            "process_killed": False,
        }

    monkeypatch.setattr(run_so101_act_rollout_with_vlm_metadata_module, "_run_rollout_command_candidate", fake_interrupt_result)
    exit_code = run_so101_act_rollout_with_vlm_metadata_module.run_so101_act_rollout_with_vlm_metadata(
        [
            "--rollout_config",
            "configs/so101_lab/rollout/act_target_conditioned_object_target_grasp_v1_10demo_200step_safety_rollout.json",
            "--task_instruction",
            "Grasp the pen.",
            "--target_name",
            "pen",
            "--scene_name",
            "phase17_interrupt_check",
            "--vlm_backend",
            "mock",
            "--vlm_config",
            "configs/so101_lab/vlm/scene_observer_v1.json",
            "--camera_role",
            "overhead",
            "--camera_config",
            "results/camera_config.json",
            "--scene_capture_mode",
            "placeholder",
            "--vlm_dry_run",
            "true",
            "--dry_run",
            "false",
            "--execute_rollout",
            "true",
            "--output_root",
            str(output_root_interrupt),
        ]
    )
    assert exit_code == 0
    run_dirs = sorted(output_root_interrupt.iterdir())
    metadata = json.loads((run_dirs[-1] / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["rollout_timed_out"] is False
    assert metadata["rollout_interrupted"] is True
    assert metadata["rollout_exception_type"] == "KeyboardInterrupt"
    assert metadata["rollout_exception_message"] == "Interrupted by user"
    assert metadata["rollout_process_terminated"] is True
    assert metadata["metadata_write_completed"] is True


def test_phase19_target_condition_action_divergence_check_builds_summary(tmp_path, monkeypatch):
    script_path = Path("scripts/check_so101_target_condition_action_divergence.py")
    assert script_path.exists()

    dataset_root = tmp_path / "target_conditioned_dataset"
    (dataset_root / "meta").mkdir(parents=True)
    (dataset_root / "data").mkdir(parents=True)
    (dataset_root / "meta" / "info.json").write_text(
        json.dumps({"repo_id": "k-uryu/so101-object-target-grasp-v1-10demo-target-conditioned"}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    class FakeDataset:
        def __init__(self, *args, **kwargs):
            del args, kwargs
            self.samples = [
                {
                    "episode_index": index,
                    "observation.state": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                    "observation.environment_state": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                }
                for index in range(10)
            ]

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, index):
            return self.samples[index]

    class FakePolicy:
        def __init__(self):
            self.config = SimpleNamespace()

        @classmethod
        def from_pretrained(cls, checkpoint_path):
            del checkpoint_path
            return cls()

        def to(self, device):
            del device
            return self

        def eval(self):
            return self

        def select_action(self, batch):
            target_condition = batch["observation.target_condition"][0]
            action = torch.zeros((1, 6), dtype=torch.float32)
            action[0, :2] = target_condition
            return action

    monkeypatch.setattr(check_so101_target_condition_action_divergence_module, "LeRobotDataset", FakeDataset)
    monkeypatch.setattr(check_so101_target_condition_action_divergence_module, "ACTPolicy", FakePolicy)

    summary, json_path, md_path = check_so101_target_condition_action_divergence_module.check_so101_target_condition_action_divergence(
        checkpoint_path=Path("results/so101_lab/act_train/object_target_grasp_v1_10demo_target_conditioned_act_200step_run/checkpoints/000200/pretrained_model"),
        dataset_root=dataset_root,
        output_dir=tmp_path / "target_condition",
        num_samples=10,
    )

    assert json_path.exists()
    assert md_path.exists()
    assert summary["checkpoint_path"].endswith("pretrained_model")
    assert summary["dataset_root"] == str(dataset_root)
    assert summary["num_samples"] == 10
    assert summary["target_names"] == ["pen", "white_box"]
    assert summary["mean_l2_diff"] > 0.0
    assert summary["mean_abs_diff"] > 0.0
    assert summary["max_abs_diff"] > 0.0
    assert summary["nonzero_diff_count"] == 10
    assert summary["divergence_detected"] is True
    assert summary["robot_used"] is False
    assert summary["rollout_executed"] is False
    assert summary["training_run"] is False
    assert summary["hub_push"] is False
    assert summary["policy_loaded"] is True
    assert summary["check_passed"] is True
    assert len(summary["samples"]) == 10
    assert summary["samples"][0]["l2_diff"] > 0.0
    assert "Phase 19" in Path("results/so101_lab/vlm/README.md").read_text(encoding="utf-8")


def test_phase19_target_condition_action_divergence_detected_false_when_policy_is_constant(tmp_path, monkeypatch):
    dataset_root = tmp_path / "target_conditioned_dataset"
    (dataset_root / "meta").mkdir(parents=True)
    (dataset_root / "data").mkdir(parents=True)
    (dataset_root / "meta" / "info.json").write_text(
        json.dumps({"repo_id": "k-uryu/so101-object-target-grasp-v1-10demo-target-conditioned"}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    class ConstantDataset:
        def __init__(self, *args, **kwargs):
            del args, kwargs
            self.samples = [
                {
                    "episode_index": index,
                    "observation.state": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                    "observation.environment_state": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                }
                for index in range(3)
            ]

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, index):
            return self.samples[index]

    class ConstantPolicy:
        def __init__(self):
            self.config = SimpleNamespace()

        @classmethod
        def from_pretrained(cls, checkpoint_path):
            del checkpoint_path
            return cls()

        def to(self, device):
            del device
            return self

        def eval(self):
            return self

        def select_action(self, batch):
            del batch
            return torch.zeros((1, 6), dtype=torch.float32)

    monkeypatch.setattr(check_so101_target_condition_action_divergence_module, "LeRobotDataset", ConstantDataset)
    monkeypatch.setattr(check_so101_target_condition_action_divergence_module, "ACTPolicy", ConstantPolicy)

    summary, _, _ = check_so101_target_condition_action_divergence_module.check_so101_target_condition_action_divergence(
        checkpoint_path=Path("results/so101_lab/act_train/object_target_grasp_v1_10demo_target_conditioned_act_200step_run/checkpoints/000200/pretrained_model"),
        dataset_root=dataset_root,
        output_dir=tmp_path / "target_condition",
        num_samples=3,
    )

    assert summary["divergence_detected"] is False
    assert summary["mean_l2_diff"] == 0.0
    assert summary["mean_abs_diff"] == 0.0
    assert summary["max_abs_diff"] == 0.0
    assert summary["nonzero_diff_count"] == 0
    assert summary["robot_used"] is False
    assert summary["rollout_executed"] is False
    assert summary["training_run"] is False
    assert summary["hub_push"] is False


def test_phase20_target_conditioned_rollout_trajectory_comparison_builds_summary(tmp_path, monkeypatch):
    script_path = Path("scripts/compare_so101_target_conditioned_rollout_trajectories.py")
    assert script_path.exists()

    pen_run_dir = tmp_path / "pen_run"
    white_box_run_dir = tmp_path / "white_box_run"
    pen_run_dir.mkdir(parents=True)
    white_box_run_dir.mkdir(parents=True)
    pen_dataset_root = tmp_path / "pen_rollout_dataset"
    white_box_dataset_root = tmp_path / "white_box_rollout_dataset"
    pen_dataset_root.mkdir(parents=True)
    white_box_dataset_root.mkdir(parents=True)
    (pen_dataset_root / "meta").mkdir(parents=True)
    (white_box_dataset_root / "meta").mkdir(parents=True)
    (pen_dataset_root / "meta" / "info.json").write_text(json.dumps({"repo_id": "k-uryu/rollout_pen"}), encoding="utf-8")
    (white_box_dataset_root / "meta" / "info.json").write_text(json.dumps({"repo_id": "k-uryu/rollout_white_box"}), encoding="utf-8")

    pen_run_dir.joinpath("metadata.json").write_text(
        json.dumps(
            {
                "run_id": "vlm_rollout_metadata_pen",
                "target_name": "pen",
                "policy_input_target_condition": [1.0, 0.0],
                "rollout_executed": True,
                "rollout_command_argv": [
                    "./.venv/bin/lerobot-rollout",
                    "--dataset.repo_id=k-uryu/rollout_pen",
                    f"--dataset.root={pen_dataset_root}",
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    white_box_run_dir.joinpath("metadata.json").write_text(
        json.dumps(
            {
                "run_id": "vlm_rollout_metadata_white_box",
                "target_name": "white_box",
                "policy_input_target_condition": [0.0, 1.0],
                "rollout_executed": True,
                "rollout_command_argv": [
                    "./.venv/bin/lerobot-rollout",
                    "--dataset.repo_id=k-uryu/rollout_white_box",
                    f"--dataset.root={white_box_dataset_root}",
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    class FakeDataset:
        def __init__(self, repo_id, root):
            self.repo_id = repo_id
            self.root = Path(root)
            offset = 0.0 if "pen" in str(root) else 1.0
            self.samples = [
                {
                    "action": torch.tensor([offset + float(index), offset + 0.5 + float(index), offset + 1.0 + float(index), offset + 1.5 + float(index), offset + 2.0 + float(index), offset + 2.5 + float(index)]),
                    "observation.state": torch.tensor([offset + float(index) * 0.1 + value for value in range(6)]),
                }
                for index in range(4)
            ]

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, index):
            return self.samples[index]

    monkeypatch.setattr(compare_so101_target_conditioned_rollout_trajectories_module, "LeRobotDataset", FakeDataset)

    summary, json_path, md_path = compare_so101_target_conditioned_rollout_trajectories_module.compare_so101_target_conditioned_rollout_trajectories(
        run_dirs=[pen_run_dir, white_box_run_dir],
        output_dir=tmp_path / "phase20_rollout_trajectory_comparison",
    )

    assert json_path.exists()
    assert md_path.exists()
    assert summary["phase"] == "phase20_rollout_trajectory_comparison"
    assert summary["num_runs"] == 2
    assert summary["targets"] == ["pen", "white_box"]
    assert summary["common_num_frames"] == 4
    assert summary["trajectory_divergence_detected"] is True
    assert summary["mean_action_l2_diff"] > 0.0
    assert summary["mean_action_abs_diff"] > 0.0
    assert summary["max_action_abs_diff"] > 0.0
    assert summary["mean_state_l2_diff"] > 0.0
    assert summary["mean_state_abs_diff"] > 0.0
    assert summary["final_state_l2_diff"] > 0.0
    assert summary["robot_used"] is False
    assert summary["rollout_executed_now"] is False
    assert summary["training_run"] is False
    assert summary["hub_push"] is False
    assert summary["source_runs_robot_used"] is True
    assert summary["runs"][0]["dataset_root"] == str(pen_dataset_root)
    assert summary["runs"][1]["dataset_root"] == str(white_box_dataset_root)
    assert summary["runs"][0]["target_condition"] == [1.0, 0.0]
    assert summary["runs"][1]["target_condition"] == [0.0, 1.0]
    assert summary["runs"][0]["action_shape"] == [6]
    assert summary["runs"][0]["state_shape"] == [6]
    assert "Phase 20" in Path("results/so101_lab/vlm/README.md").read_text(encoding="utf-8")


def test_phase20_target_conditioned_rollout_trajectory_comparison_detected_false_when_trajectories_match(tmp_path, monkeypatch):
    pen_run_dir = tmp_path / "pen_run"
    white_box_run_dir = tmp_path / "white_box_run"
    pen_run_dir.mkdir(parents=True)
    white_box_run_dir.mkdir(parents=True)
    pen_dataset_root = tmp_path / "pen_rollout_dataset"
    white_box_dataset_root = tmp_path / "white_box_rollout_dataset"
    pen_dataset_root.mkdir(parents=True)
    white_box_dataset_root.mkdir(parents=True)
    (pen_dataset_root / "meta").mkdir(parents=True)
    (white_box_dataset_root / "meta").mkdir(parents=True)
    (pen_dataset_root / "meta" / "info.json").write_text(json.dumps({"repo_id": "k-uryu/rollout_pen"}), encoding="utf-8")
    (white_box_dataset_root / "meta" / "info.json").write_text(json.dumps({"repo_id": "k-uryu/rollout_white_box"}), encoding="utf-8")

    pen_run_dir.joinpath("metadata.json").write_text(
        json.dumps(
            {
                "run_id": "vlm_rollout_metadata_pen",
                "target_name": "pen",
                "policy_input_target_condition": [1.0, 0.0],
                "rollout_executed": True,
                "rollout_command_argv": [
                    "./.venv/bin/lerobot-rollout",
                    "--dataset.repo_id=k-uryu/rollout_pen",
                    f"--dataset.root={pen_dataset_root}",
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    white_box_run_dir.joinpath("metadata.json").write_text(
        json.dumps(
            {
                "run_id": "vlm_rollout_metadata_white_box",
                "target_name": "white_box",
                "policy_input_target_condition": [0.0, 1.0],
                "rollout_executed": True,
                "rollout_command_argv": [
                    "./.venv/bin/lerobot-rollout",
                    "--dataset.repo_id=k-uryu/rollout_white_box",
                    f"--dataset.root={white_box_dataset_root}",
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    class IdenticalDataset:
        def __init__(self, repo_id, root):
            self.repo_id = repo_id
            self.root = Path(root)
            self.samples = [
                {
                    "action": torch.zeros(6, dtype=torch.float32),
                    "observation.state": torch.ones(6, dtype=torch.float32),
                }
                for _ in range(3)
            ]

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, index):
            return self.samples[index]

    monkeypatch.setattr(compare_so101_target_conditioned_rollout_trajectories_module, "LeRobotDataset", IdenticalDataset)

    summary, _, _ = compare_so101_target_conditioned_rollout_trajectories_module.compare_so101_target_conditioned_rollout_trajectories(
        run_dirs=[pen_run_dir, white_box_run_dir],
        output_dir=tmp_path / "phase20_rollout_trajectory_comparison",
    )

    assert summary["trajectory_divergence_detected"] is False
    assert summary["mean_action_l2_diff"] == 0.0
    assert summary["mean_action_abs_diff"] == 0.0
    assert summary["max_action_abs_diff"] == 0.0
    assert summary["final_state_l2_diff"] == 0.0
    assert summary["robot_used"] is False
    assert summary["rollout_executed_now"] is False
    assert summary["training_run"] is False
    assert summary["hub_push"] is False


def test_phase21_target_conditioned_action_dimension_analysis_builds_summary(tmp_path, monkeypatch):
    script_path = Path("scripts/analyze_so101_target_conditioned_action_dimensions.py")
    assert script_path.exists()

    pen_run_dir = tmp_path / "pen_run"
    white_box_run_dir = tmp_path / "white_box_run"
    pen_run_dir.mkdir(parents=True)
    white_box_run_dir.mkdir(parents=True)
    pen_dataset_root = tmp_path / "pen_rollout_dataset"
    white_box_dataset_root = tmp_path / "white_box_rollout_dataset"
    pen_dataset_root.mkdir(parents=True)
    white_box_dataset_root.mkdir(parents=True)
    (pen_dataset_root / "meta").mkdir(parents=True)
    (white_box_dataset_root / "meta").mkdir(parents=True)
    (pen_dataset_root / "meta" / "info.json").write_text(
        json.dumps({"repo_id": "k-uryu/rollout_pen", "action_names": ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"], "state_names": ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]}),
        encoding="utf-8",
    )
    (white_box_dataset_root / "meta" / "info.json").write_text(
        json.dumps({"repo_id": "k-uryu/rollout_white_box", "action_names": ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"], "state_names": ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]}),
        encoding="utf-8",
    )

    pen_run_dir.joinpath("metadata.json").write_text(
        json.dumps(
            {
                "run_id": "vlm_rollout_metadata_pen",
                "target_name": "pen",
                "policy_input_target_condition": [1.0, 0.0],
                "rollout_executed": True,
                "rollout_command_argv": [
                    "./.venv/bin/lerobot-rollout",
                    "--dataset.repo_id=k-uryu/rollout_pen",
                    f"--dataset.root={pen_dataset_root}",
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    white_box_run_dir.joinpath("metadata.json").write_text(
        json.dumps(
            {
                "run_id": "vlm_rollout_metadata_white_box",
                "target_name": "white_box",
                "policy_input_target_condition": [0.0, 1.0],
                "rollout_executed": True,
                "rollout_command_argv": [
                    "./.venv/bin/lerobot-rollout",
                    "--dataset.repo_id=k-uryu/rollout_white_box",
                    f"--dataset.root={white_box_dataset_root}",
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    class FakeDataset:
        def __init__(self, repo_id, root):
            self.repo_id = repo_id
            self.root = Path(root)
            is_pen = "pen" in str(root)
            self.samples = [
                {
                    "action": torch.tensor(
                        [
                            (-5.0 + index) if is_pen else (5.0 + index),
                            1.0 + index,
                            2.0 + index,
                            3.0 + index,
                            4.0 + index,
                            (5.0 + index) if is_pen else (25.0 + index),
                        ],
                        dtype=torch.float32,
                    ),
                    "observation.state": torch.tensor(
                        [
                            float(index),
                            1.0 + float(index),
                            2.0 + float(index),
                            3.0 + float(index),
                            4.0 + float(index),
                            float(index) if is_pen else 10.0 + 3.0 * float(index),
                        ],
                        dtype=torch.float32,
                    ),
                }
                for index in range(4)
            ]

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, index):
            return self.samples[index]

    monkeypatch.setattr(analyze_so101_target_conditioned_action_dimensions_module, "LeRobotDataset", FakeDataset)

    summary, json_path, md_path = analyze_so101_target_conditioned_action_dimensions_module.analyze_so101_target_conditioned_action_dimensions(
        run_dirs=[pen_run_dir, white_box_run_dir],
        output_dir=tmp_path / "phase21_action_dimension_analysis",
    )

    assert json_path.exists()
    assert md_path.exists()
    assert summary["phase"] == "phase21_action_dimension_analysis"
    assert summary["source_phase20_summary"].endswith("trajectory_comparison_summary.json")
    assert summary["trajectory_divergence_detected"] is True
    assert summary["robot_used"] is False
    assert summary["rollout_executed_now"] is False
    assert summary["training_run"] is False
    assert summary["hub_push"] is False
    assert summary["dominant_action_dimension"] == "gripper"
    assert summary["dominant_state_dimension"] == "gripper"
    assert summary["top_action_diff_dims"][0]["name"] == "gripper"
    assert summary["top_state_delta_diff_dims"][0]["name"] == "gripper"
    assert any(row["sign_changed"] for row in summary["action_dimensions"])
    assert len(summary["action_dimensions"]) == 6
    assert len(summary["state_dimensions"]) == 6
    assert "Phase 21" in Path("results/so101_lab/vlm/README.md").read_text(encoding="utf-8")


def test_phase21_target_conditioned_action_dimension_analysis_detected_false_when_trajectories_match(tmp_path, monkeypatch):
    pen_run_dir = tmp_path / "pen_run"
    white_box_run_dir = tmp_path / "white_box_run"
    pen_run_dir.mkdir(parents=True)
    white_box_run_dir.mkdir(parents=True)
    pen_dataset_root = tmp_path / "pen_rollout_dataset"
    white_box_dataset_root = tmp_path / "white_box_rollout_dataset"
    pen_dataset_root.mkdir(parents=True)
    white_box_dataset_root.mkdir(parents=True)
    (pen_dataset_root / "meta").mkdir(parents=True)
    (white_box_dataset_root / "meta").mkdir(parents=True)
    (pen_dataset_root / "meta" / "info.json").write_text(json.dumps({"repo_id": "k-uryu/rollout_pen"}), encoding="utf-8")
    (white_box_dataset_root / "meta" / "info.json").write_text(json.dumps({"repo_id": "k-uryu/rollout_white_box"}), encoding="utf-8")

    pen_run_dir.joinpath("metadata.json").write_text(
        json.dumps(
            {
                "run_id": "vlm_rollout_metadata_pen",
                "target_name": "pen",
                "policy_input_target_condition": [1.0, 0.0],
                "rollout_executed": True,
                "rollout_command_argv": [
                    "./.venv/bin/lerobot-rollout",
                    "--dataset.repo_id=k-uryu/rollout_pen",
                    f"--dataset.root={pen_dataset_root}",
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    white_box_run_dir.joinpath("metadata.json").write_text(
        json.dumps(
            {
                "run_id": "vlm_rollout_metadata_white_box",
                "target_name": "white_box",
                "policy_input_target_condition": [0.0, 1.0],
                "rollout_executed": True,
                "rollout_command_argv": [
                    "./.venv/bin/lerobot-rollout",
                    "--dataset.repo_id=k-uryu/rollout_white_box",
                    f"--dataset.root={white_box_dataset_root}",
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    class IdenticalDataset:
        def __init__(self, repo_id, root):
            self.repo_id = repo_id
            self.root = Path(root)
            self.samples = [
                {
                    "action": torch.zeros(6, dtype=torch.float32),
                    "observation.state": torch.ones(6, dtype=torch.float32),
                }
                for _ in range(3)
            ]

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, index):
            return self.samples[index]

    monkeypatch.setattr(analyze_so101_target_conditioned_action_dimensions_module, "LeRobotDataset", IdenticalDataset)

    summary, _, _ = analyze_so101_target_conditioned_action_dimensions_module.analyze_so101_target_conditioned_action_dimensions(
        run_dirs=[pen_run_dir, white_box_run_dir],
        output_dir=tmp_path / "phase21_action_dimension_analysis",
    )

    assert summary["trajectory_divergence_detected"] is False
    assert summary["mean_action_l2_diff"] == 0.0
    assert summary["mean_action_abs_diff"] == 0.0
    assert summary["max_action_abs_diff"] == 0.0
    assert summary["robot_used"] is False
    assert summary["rollout_executed_now"] is False
    assert summary["training_run"] is False
    assert summary["hub_push"] is False


def test_phase22_same_scene_ab_comparison_builds_summary(tmp_path, monkeypatch):
    script_path = Path("scripts/compare_so101_target_conditioned_rollout_trajectories.py")
    assert script_path.exists()

    pen_run_dir = tmp_path / "pen_run"
    white_box_run_dir = tmp_path / "white_box_run"
    pen_run_dir.mkdir(parents=True)
    white_box_run_dir.mkdir(parents=True)
    pen_dataset_root = tmp_path / "pen_rollout_dataset"
    white_box_dataset_root = tmp_path / "white_box_rollout_dataset"
    pen_dataset_root.mkdir(parents=True)
    white_box_dataset_root.mkdir(parents=True)
    (pen_dataset_root / "meta").mkdir(parents=True)
    (white_box_dataset_root / "meta").mkdir(parents=True)
    (pen_dataset_root / "meta" / "info.json").write_text(json.dumps({"repo_id": "k-uryu/rollout_pen"}), encoding="utf-8")
    (white_box_dataset_root / "meta" / "info.json").write_text(json.dumps({"repo_id": "k-uryu/rollout_white_box"}), encoding="utf-8")

    pen_run_dir.joinpath("metadata.json").write_text(
        json.dumps(
            {
                "run_id": "vlm_rollout_metadata_pen",
                "target_name": "pen",
                "policy_input_target_condition": [1.0, 0.0],
                "rollout_executed": True,
                "rollout_command_argv": [
                    "./.venv/bin/lerobot-rollout",
                    "--dataset.repo_id=k-uryu/rollout_pen",
                    f"--dataset.root={pen_dataset_root}",
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    white_box_run_dir.joinpath("metadata.json").write_text(
        json.dumps(
            {
                "run_id": "vlm_rollout_metadata_white_box",
                "target_name": "white_box",
                "policy_input_target_condition": [0.0, 1.0],
                "rollout_executed": True,
                "rollout_command_argv": [
                    "./.venv/bin/lerobot-rollout",
                    "--dataset.repo_id=k-uryu/rollout_white_box",
                    f"--dataset.root={white_box_dataset_root}",
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    class FakeDataset:
        def __init__(self, repo_id, root):
            self.repo_id = repo_id
            self.root = Path(root)
            self.samples = [
                {
                    "action": torch.tensor([float(index)] * 6, dtype=torch.float32),
                    "observation.state": torch.tensor([float(index)] * 6, dtype=torch.float32),
                }
                for index in range(4)
            ]

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, index):
            return self.samples[index]

    monkeypatch.setattr(compare_so101_target_conditioned_rollout_trajectories_module, "LeRobotDataset", FakeDataset)

    summary, json_path, md_path = compare_so101_target_conditioned_rollout_trajectories_module.compare_so101_target_conditioned_rollout_trajectories(
        run_dirs=[pen_run_dir, white_box_run_dir],
        output_dir=tmp_path / "phase22_same_scene_ab_comparison",
    )

    assert json_path.exists()
    assert md_path.exists()
    assert summary["trajectory_divergence_detected"] is False
    assert summary["robot_used"] is False
    assert summary["rollout_executed_now"] is False
    assert summary["training_run"] is False
    assert summary["hub_push"] is False
    assert summary["source_runs_robot_used"] is True
    assert "Phase 22" in Path("results/so101_lab/vlm/README.md").read_text(encoding="utf-8")


def test_phase23_same_scene_action_dimension_analysis_builds_summary(tmp_path, monkeypatch):
    script_path = Path("scripts/analyze_so101_target_conditioned_action_dimensions.py")
    assert script_path.exists()

    pen_run_dir = tmp_path / "pen_run"
    white_box_run_dir = tmp_path / "white_box_run"
    pen_run_dir.mkdir(parents=True)
    white_box_run_dir.mkdir(parents=True)
    pen_dataset_root = tmp_path / "pen_rollout_dataset"
    white_box_dataset_root = tmp_path / "white_box_rollout_dataset"
    pen_dataset_root.mkdir(parents=True)
    white_box_dataset_root.mkdir(parents=True)
    (pen_dataset_root / "meta").mkdir(parents=True)
    (white_box_dataset_root / "meta").mkdir(parents=True)
    (pen_dataset_root / "meta" / "info.json").write_text(
        json.dumps({"repo_id": "k-uryu/rollout_pen", "action_names": ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"], "state_names": ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]}),
        encoding="utf-8",
    )
    (white_box_dataset_root / "meta" / "info.json").write_text(
        json.dumps({"repo_id": "k-uryu/rollout_white_box", "action_names": ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"], "state_names": ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]}),
        encoding="utf-8",
    )

    pen_run_dir.joinpath("metadata.json").write_text(
        json.dumps(
            {
                "run_id": "vlm_rollout_metadata_20260623_145054",
                "target_name": "pen",
                "policy_input_target_condition": [1.0, 0.0],
                "rollout_executed": True,
                "rollout_command_argv": [
                    "./.venv/bin/lerobot-rollout",
                    "--dataset.repo_id=k-uryu/rollout_pen",
                    f"--dataset.root={pen_dataset_root}",
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    white_box_run_dir.joinpath("metadata.json").write_text(
        json.dumps(
            {
                "run_id": "vlm_rollout_metadata_20260623_145223",
                "target_name": "white_box",
                "policy_input_target_condition": [0.0, 1.0],
                "rollout_executed": True,
                "rollout_command_argv": [
                    "./.venv/bin/lerobot-rollout",
                    "--dataset.repo_id=k-uryu/rollout_white_box",
                    f"--dataset.root={white_box_dataset_root}",
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    class FakeDataset:
        def __init__(self, repo_id, root):
            self.repo_id = repo_id
            self.root = Path(root)
            is_pen = "pen" in str(root)
            self.samples = [
                {
                    "action": torch.tensor([(-5.0 + index) if is_pen else (5.0 + index), 1.0 + index, 2.0 + index, 3.0 + index, 4.0 + index, (5.0 + index) if is_pen else (25.0 + index)], dtype=torch.float32),
                    "observation.state": torch.tensor([float(index), 1.0 + float(index), 2.0 + float(index), 3.0 + float(index), 4.0 + float(index), float(index) if is_pen else 10.0 + 3.0 * float(index)], dtype=torch.float32),
                }
                for index in range(4)
            ]

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, index):
            return self.samples[index]

    monkeypatch.setattr(analyze_so101_target_conditioned_action_dimensions_module, "LeRobotDataset", FakeDataset)

    summary, json_path, md_path = analyze_so101_target_conditioned_action_dimensions_module.analyze_so101_target_conditioned_action_dimensions(
        run_dirs=[pen_run_dir, white_box_run_dir],
        output_dir=tmp_path / "phase23_same_scene_action_dimension_analysis",
    )

    assert json_path.exists()
    assert md_path.exists()
    assert summary["phase"] == "phase23_action_dimension_analysis"
    assert summary["robot_used"] is False
    assert summary["rollout_executed_now"] is False
    assert summary["training_run"] is False
    assert summary["hub_push"] is False
    assert "Phase 23" in Path("results/so101_lab/vlm/README.md").read_text(encoding="utf-8")


def test_phase24_target_direction_proxy_builds_summary(tmp_path, monkeypatch):
    script_path = Path("scripts/check_so101_target_direction_proxy.py")
    assert script_path.exists()

    direction_labels_path = Path("configs/so101_lab/target_condition/phase24_same_scene_direction_labels.json")
    assert direction_labels_path.exists()
    direction_labels = json.loads(direction_labels_path.read_text(encoding="utf-8"))
    assert direction_labels["positive_shoulder_pan_label"] == "right"
    assert direction_labels["negative_shoulder_pan_label"] == "left"

    pen_run_dir = tmp_path / "pen_run"
    white_box_run_dir = tmp_path / "white_box_run"
    pen_run_dir.mkdir(parents=True)
    white_box_run_dir.mkdir(parents=True)
    pen_dataset_root = tmp_path / "pen_rollout_dataset"
    white_box_dataset_root = tmp_path / "white_box_rollout_dataset"
    pen_dataset_root.mkdir(parents=True)
    white_box_dataset_root.mkdir(parents=True)
    (pen_dataset_root / "meta").mkdir(parents=True)
    (white_box_dataset_root / "meta").mkdir(parents=True)
    (pen_dataset_root / "meta" / "info.json").write_text(
        json.dumps({"repo_id": "k-uryu/rollout_pen", "state_names": ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]}),
        encoding="utf-8",
    )
    (white_box_dataset_root / "meta" / "info.json").write_text(
        json.dumps({"repo_id": "k-uryu/rollout_white_box", "state_names": ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]}),
        encoding="utf-8",
    )

    pen_run_dir.joinpath("metadata.json").write_text(
        json.dumps(
            {
                "run_id": "vlm_rollout_metadata_20260623_145054",
                "target_name": "pen",
                "policy_input_target_condition": [1.0, 0.0],
                "rollout_command_argv": [
                    "./.venv/bin/lerobot-rollout",
                    "--dataset.repo_id=k-uryu/rollout_pen",
                    f"--dataset.root={pen_dataset_root}",
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    white_box_run_dir.joinpath("metadata.json").write_text(
        json.dumps(
            {
                "run_id": "vlm_rollout_metadata_20260623_145223",
                "target_name": "white_box",
                "policy_input_target_condition": [0.0, 1.0],
                "rollout_command_argv": [
                    "./.venv/bin/lerobot-rollout",
                    "--dataset.repo_id=k-uryu/rollout_white_box",
                    f"--dataset.root={white_box_dataset_root}",
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    class FakeDataset:
        def __init__(self, repo_id, root):
            self.repo_id = repo_id
            self.root = Path(root)
            is_pen = "pen" in str(root)
            self.samples = []
            for index in range(6):
                if is_pen:
                    shoulder_pan = 10.0 if index == 0 else 10.0
                else:
                    shoulder_pan = 5.0 + 0.5 * index
                self.samples.append(
                    {
                        "observation.state": torch.tensor(
                            [
                                shoulder_pan,
                                1.0 + float(index),
                                2.0 + float(index),
                                3.0 + float(index),
                                4.0 + float(index),
                                5.0 + float(index),
                            ],
                            dtype=torch.float32,
                        ),
                        "action": torch.tensor([float(index)] * 6, dtype=torch.float32),
                    }
                )

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, index):
            return self.samples[index]

    monkeypatch.setattr(check_so101_target_direction_proxy_module, "LeRobotDataset", FakeDataset)

    summary, json_path, md_path = check_so101_target_direction_proxy_module.check_so101_target_direction_proxy(
        run_dirs=[pen_run_dir, white_box_run_dir],
        direction_labels=direction_labels_path,
        output_dir=tmp_path / "phase24_target_direction_proxy_check",
    )

    assert json_path.exists()
    assert md_path.exists()
    assert summary["phase"] == "phase24_target_direction_proxy_check"
    assert summary["source_phase"] == "phase22_same_scene_ab"
    assert summary["num_runs"] == 2
    assert summary["num_clear_labels"] == 1
    assert summary["num_direction_proxy_matches"] == 1
    assert summary["direction_proxy_match_rate"] == 1.0
    assert summary["all_clear_runs_match"] is True
    assert summary["direction_proxy_evaluable"] is True
    assert summary["robot_used"] is False
    assert summary["rollout_executed_now"] is False
    assert summary["training_run"] is False
    assert summary["hub_push"] is False
    assert summary["checkpoint_modified"] is False
    assert summary["source_runs_robot_used"] is True
    assert summary["runs"][0]["target_name"] == "pen"
    assert summary["runs"][0]["initial_motion_expected_label"] == "left"
    assert summary["runs"][0]["direction_proxy_unclear"] is True
    assert summary["runs"][1]["initial_motion_expected_label"] == "right"
    assert summary["runs"][1]["direction_proxy_match"] is True
    assert "Phase 24" in Path("results/so101_lab/vlm/README.md").read_text(encoding="utf-8")


def test_phase24_target_direction_proxy_detects_unclear_labels(tmp_path, monkeypatch):
    pen_run_dir = tmp_path / "pen_run"
    white_box_run_dir = tmp_path / "white_box_run"
    pen_run_dir.mkdir(parents=True)
    white_box_run_dir.mkdir(parents=True)
    pen_dataset_root = tmp_path / "pen_rollout_dataset"
    white_box_dataset_root = tmp_path / "white_box_rollout_dataset"
    pen_dataset_root.mkdir(parents=True)
    white_box_dataset_root.mkdir(parents=True)
    (pen_dataset_root / "meta").mkdir(parents=True)
    (white_box_dataset_root / "meta").mkdir(parents=True)
    (pen_dataset_root / "meta" / "info.json").write_text(json.dumps({"repo_id": "k-uryu/rollout_pen"}), encoding="utf-8")
    (white_box_dataset_root / "meta" / "info.json").write_text(json.dumps({"repo_id": "k-uryu/rollout_white_box"}), encoding="utf-8")

    pen_run_dir.joinpath("metadata.json").write_text(
        json.dumps(
            {
                "run_id": "vlm_rollout_metadata_20260623_145054",
                "target_name": "pen",
                "policy_input_target_condition": [1.0, 0.0],
                "rollout_command_argv": [
                    "./.venv/bin/lerobot-rollout",
                    "--dataset.repo_id=k-uryu/rollout_pen",
                    f"--dataset.root={pen_dataset_root}",
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    white_box_run_dir.joinpath("metadata.json").write_text(
        json.dumps(
            {
                "run_id": "vlm_rollout_metadata_20260623_145223",
                "target_name": "white_box",
                "policy_input_target_condition": [0.0, 1.0],
                "rollout_command_argv": [
                    "./.venv/bin/lerobot-rollout",
                    "--dataset.repo_id=k-uryu/rollout_white_box",
                    f"--dataset.root={white_box_dataset_root}",
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    class FakeDataset:
        def __init__(self, repo_id, root):
            self.repo_id = repo_id
            self.root = Path(root)
            is_pen = "pen" in str(root)
            self.samples = []
            for index in range(6):
                if is_pen:
                    shoulder_pan = 10.0  # zero delta -> unclear proxy
                else:
                    shoulder_pan = 5.0 + 0.5 * index
                self.samples.append(
                    {
                        "observation.state": torch.tensor(
                            [
                                shoulder_pan,
                                1.0 + float(index),
                                2.0 + float(index),
                                3.0 + float(index),
                                4.0 + float(index),
                                5.0 + float(index),
                            ],
                            dtype=torch.float32,
                        ),
                        "action": torch.tensor([float(index)] * 6, dtype=torch.float32),
                    }
                )

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, index):
            return self.samples[index]

    temp_direction_labels = tmp_path / "direction_labels_unclear.json"
    temp_direction_labels.write_text(
        json.dumps(
            {
                "config_name": "direction_labels_unclear",
                "initial_motion_proxy_dimension": "shoulder_pan",
                "initial_motion_window_frames": 5,
                "positive_shoulder_pan_label": "right",
                "negative_shoulder_pan_label": "left",
                "unclear_label": "unclear",
                "runs": [
                    {"run_id": "vlm_rollout_metadata_20260623_145054", "target_name": "pen", "target_position_label": "left"},
                    {"run_id": "vlm_rollout_metadata_20260623_145223", "target_name": "white_box", "target_position_label": "right"},
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(check_so101_target_direction_proxy_module, "LeRobotDataset", FakeDataset)

    summary, _, _ = check_so101_target_direction_proxy_module.check_so101_target_direction_proxy(
        run_dirs=[pen_run_dir, white_box_run_dir],
        direction_labels=temp_direction_labels,
        output_dir=tmp_path / "phase24_target_direction_proxy_check_unclear",
    )

    assert summary["num_runs"] == 2
    assert summary["num_clear_labels"] == 1
    assert summary["num_direction_proxy_matches"] == 1
    assert summary["direction_proxy_match_rate"] == 1.0
    assert summary["direction_proxy_evaluable"] is True
    assert summary["runs"][0]["initial_motion_proxy_label"] == "unclear"
    assert summary["runs"][0]["direction_proxy_unclear"] is True


def test_summarize_so101_vlm_rollout_metadata_run_builds_audit_summary(tmp_path):
    run_dir = tmp_path / "vlm_rollout_metadata_20260622_161929"
    run_dir.mkdir(parents=True)
    scene_observation_dir = run_dir / "scene_observer_runs" / "scene_observation_20260622_161931"
    scene_observation_dir.mkdir(parents=True)
    scene_image_dir = run_dir / "scene_images"
    scene_image_dir.mkdir(parents=True)
    rollout_stdout_path = run_dir / "rollout_stdout.txt"
    rollout_stderr_path = run_dir / "rollout_stderr.txt"
    scene_observation_path = scene_observation_dir / "scene_observation.json"
    scene_image_path = scene_image_dir / "scene.png"
    scene_metadata_path = scene_image_dir / "scene.json"

    scene_image_path.write_bytes(b"fake image")
    scene_metadata_path.write_text("{}", encoding="utf-8")
    rollout_stdout_path.write_text("Episode saved (total: 1, elapsed: 10.0s)\nRollout finished\n", encoding="utf-8")
    rollout_stderr_path.write_text("Record loop is running slower (0.6 Hz) than the target FPS (10.0 Hz).\n", encoding="utf-8")
    scene_observation_path.write_text(
        json.dumps(
            {
                "target_visible": True,
                "target_location": "front center",
                "confidence": 0.82,
                "target_name_match": True,
                "validation": {"valid": True},
                "vlm_safety_gate_enabled": True,
                "vlm_safety_gate_passed": True,
                "vlm_safety_gate_reasons": [],
                "min_vlm_confidence": 0.5,
                "require_target_visible": True,
                "require_validation_valid": True,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (run_dir / "metadata.json").write_text(
        json.dumps(
            {
                "run_id": run_dir.name,
                "task_instruction": "Grasp the pen.",
                "target_name": "pen",
                "scene_image_path": str(scene_image_path),
                "scene_observation_path": str(scene_observation_path),
                "rollout_executed": True,
                "rollout_returncode": 0,
                "rollout_stdout_path": str(rollout_stdout_path),
                "rollout_stderr_path": str(rollout_stderr_path),
                "rollout_wall_timeout_s": 40.0,
                "rollout_timed_out": False,
                "rollout_interrupted": False,
                "rollout_exception_type": "",
                "rollout_exception_message": "",
                "rollout_process_terminated": False,
                "rollout_process_killed": False,
                "metadata_write_completed": True,
                "rollout_command_argv": [
                    "./.venv/bin/lerobot-rollout",
                    "--dataset.push_to_hub=false",
                    "--fps=10",
                ],
                "note": "VLM observation is logged for metadata only and does not affect ACT actions.",
                "fps_override": 5,
                "episode_time_s_override": 10,
                "target_condition_passed_to_policy_input": True,
                "policy_input_target_condition": [1.0, 0.0],
                "vlm_safety_gate_enabled": True,
                "vlm_safety_gate_passed": True,
                "vlm_safety_gate_reasons": [],
                "min_vlm_confidence": 0.5,
                "require_target_visible": True,
                "require_validation_valid": True,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    summary = summarize_so101_vlm_rollout_metadata_run_module.build_audit_summary(run_dir)

    assert (run_dir / "audit_summary.json").exists()
    assert (run_dir / "audit_summary.md").exists()
    assert summary["rollout_finished"] is True
    assert summary["episode_saved"] is True
    assert summary["slow_loop_warning_detected"] is True
    assert summary["hub_push_disabled"] is True
    assert summary["fps_override"] == 5
    assert summary["episode_time_s_override"] == 10
    assert summary["validation_valid"] is True
    assert summary["rollout_wall_timeout_s"] == 40.0
    assert summary["rollout_timed_out"] is False
    assert summary["rollout_interrupted"] is False
    assert summary["rollout_process_terminated"] is False
    assert summary["rollout_process_killed"] is False
    assert summary["metadata_write_completed"] is True
    assert summary["target_name_match"] is True
    assert summary["target_visible"] is True
    assert summary["target_location"] == "front center"
    assert summary["confidence"] == 0.82
    assert summary["target_condition_passed_to_policy_input"] is True
    assert summary["policy_input_target_condition"] == [1.0, 0.0]
    assert summary["vlm_safety_gate_enabled"] is True
    assert summary["vlm_safety_gate_passed"] is True
    assert summary["vlm_safety_gate_reasons"] == []
    assert summary["min_vlm_confidence"] == 0.5
    assert summary["require_target_visible"] is True
    assert summary["require_validation_valid"] is True


def test_compare_so101_vlm_rollout_metadata_runs_builds_comparison_summary(tmp_path):
    assert Path("scripts/compare_so101_vlm_rollout_metadata_runs.py").exists()
    run_root = tmp_path / "vlm_rollout_metadata"
    run_ids = ["vlm_rollout_metadata_20260622_164311", "vlm_rollout_metadata_20260622_164507"]
    inputs = [
        {
            "run_id": run_ids[0],
            "target_name": "pen",
            "task_instruction": "Grasp the pen.",
            "confidence": 0.82,
        },
        {
            "run_id": run_ids[1],
            "target_name": "white_box",
            "task_instruction": "Grasp the white box.",
            "confidence": 0.75,
        },
    ]

    for item in inputs:
        run_dir = run_root / item["run_id"]
        run_dir.mkdir(parents=True)
        scene_observation_dir = run_dir / "scene_observer_runs" / f"scene_observation_{item['run_id']}"
        scene_observation_dir.mkdir(parents=True)
        scene_image_dir = run_dir / "scene_images"
        scene_image_dir.mkdir(parents=True)
        rollout_stdout_path = run_dir / "rollout_stdout.txt"
        rollout_stderr_path = run_dir / "rollout_stderr.txt"
        scene_observation_path = scene_observation_dir / "scene_observation.json"
        scene_image_path = scene_image_dir / f"{item['target_name']}.png"
        scene_metadata_path = scene_image_dir / f"{item['target_name']}.json"

        scene_image_path.write_bytes(b"fake image")
        scene_metadata_path.write_text("{}", encoding="utf-8")
        rollout_stdout_path.write_text("Episode saved (total: 1, elapsed: 10.0s)\nRollout finished\n", encoding="utf-8")
        rollout_stderr_path.write_text("", encoding="utf-8")
        scene_observation_path.write_text(
            json.dumps(
                {
                    "target_name": item["target_name"],
                    "target_visible": True,
                    "target_location": "front center",
                    "confidence": item["confidence"],
                    "target_name_match": True,
                    "validation": {"valid": True},
                    "vlm_safety_gate_enabled": True,
                    "vlm_safety_gate_passed": True,
                    "vlm_safety_gate_reasons": [],
                    "min_vlm_confidence": 0.5,
                    "require_target_visible": True,
                    "require_validation_valid": True,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        (run_dir / "metadata.json").write_text(
            json.dumps(
                {
                    "run_id": item["run_id"],
                    "task_instruction": item["task_instruction"],
                    "target_name": item["target_name"],
                    "scene_image_path": str(scene_image_path),
                    "scene_observation_path": str(scene_observation_path),
                "rollout_executed": True,
                "rollout_returncode": 0,
                "rollout_stdout_path": str(rollout_stdout_path),
                "rollout_stderr_path": str(rollout_stderr_path),
                "rollout_wall_timeout_s": 40.0,
                "rollout_timed_out": False,
                "rollout_interrupted": False,
                "rollout_exception_type": "",
                "rollout_exception_message": "",
                "rollout_process_terminated": False,
                "rollout_process_killed": False,
                "metadata_write_completed": True,
                "rollout_command_argv": [
                    "./.venv/bin/lerobot-rollout",
                    "--dataset.push_to_hub=false",
                ],
                "note": "VLM observation is logged for metadata only and does not affect ACT actions.",
                "fps_override": 5,
                "episode_time_s_override": 10,
                "target_condition_passed_to_policy_input": True,
                "policy_input_target_condition": [1.0, 0.0],
                "vlm_safety_gate_enabled": True,
                "vlm_safety_gate_passed": True,
                "vlm_safety_gate_reasons": [],
                    "min_vlm_confidence": 0.5,
                    "require_target_visible": True,
                    "require_validation_valid": True,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    output_dir = tmp_path / "phase6_comparison"
    summary = compare_so101_vlm_rollout_metadata_runs_module.generate_comparison_summary(
        [run_root / run_ids[0], run_root / run_ids[1]],
        output_dir,
    )

    assert (output_dir / "comparison_summary.json").exists()
    assert (output_dir / "comparison_summary.md").exists()
    assert summary["total_runs"] == 2
    assert summary["success_count"] == 2
    assert summary["rollout_returncode_zero_count"] == 2
    assert summary["episode_saved_count"] == 2
    assert summary["rollout_finished_count"] == 2
    assert summary["hub_push_disabled_count"] == 2
    assert summary["slow_loop_warning_count"] == 0
    assert summary["rollout_timed_out_count"] == 0
    assert summary["rollout_interrupted_count"] == 0
    assert summary["rollout_process_terminated_count"] == 0
    assert summary["metadata_write_completed_count"] == 2
    assert summary["target_visible_count"] == 2
    assert summary["target_name_match_count"] == 2
    assert summary["validation_valid_count"] == 2
    assert summary["vlm_safety_gate_enabled_count"] == 2
    assert summary["vlm_safety_gate_passed_count"] == 2
    assert summary["vlm_safety_gate_blocked_count"] == 0
    assert summary["targets"]["pen"]["total_runs"] == 1
    assert summary["targets"]["white_box"]["total_runs"] == 1
    assert summary["targets"]["pen"]["target_visible_count"] == 1
    assert summary["targets"]["white_box"]["target_visible_count"] == 1
    assert summary["targets"]["pen"]["mean_confidence"] == 0.82
    assert summary["targets"]["white_box"]["mean_confidence"] == 0.75
    assert summary["targets"]["pen"]["metadata_write_completed_count"] == 1
    assert summary["targets"]["white_box"]["rollout_process_terminated_count"] == 0
    assert summary["targets"]["pen"]["vlm_safety_gate_enabled_count"] == 1
    assert summary["targets"]["white_box"]["vlm_safety_gate_passed_count"] == 1
    assert [run["target_name"] for run in summary["runs"]] == ["pen", "white_box"]
    assert "comparison_summary_json_path" in summary
    assert "comparison_summary_md_path" in summary
    assert "Phase 6" in Path("results/so101_lab/vlm/README.md").read_text(encoding="utf-8")


def test_build_so101_vlm_rollout_research_summary_builds_phase7_summary(tmp_path):
    comparison_summary_path = tmp_path / "comparison_summary.json"
    comparison_summary_path.write_text(
        json.dumps(
            {
                "total_runs": 2,
                "success_count": 2,
                "rollout_returncode_zero_count": 2,
                "episode_saved_count": 2,
                "rollout_finished_count": 2,
                "hub_push_disabled_count": 2,
                "slow_loop_warning_count": 0,
                "target_visible_count": 2,
                "target_name_match_count": 2,
                "validation_valid_count": 2,
                "targets": {
                    "pen": {
                        "total_runs": 1,
                        "success_count": 1,
                        "rollout_returncode_zero_count": 1,
                        "episode_saved_count": 1,
                        "rollout_finished_count": 1,
                        "hub_push_disabled_count": 1,
                        "slow_loop_warning_count": 0,
                        "target_visible_count": 1,
                        "target_name_match_count": 1,
                        "validation_valid_count": 1,
                        "mean_confidence": 0.82,
                        "run_ids": ["vlm_rollout_metadata_20260622_164311"],
                    },
                    "white_box": {
                        "total_runs": 1,
                        "success_count": 1,
                        "rollout_returncode_zero_count": 1,
                        "episode_saved_count": 1,
                        "rollout_finished_count": 1,
                        "hub_push_disabled_count": 1,
                        "slow_loop_warning_count": 0,
                        "target_visible_count": 1,
                        "target_name_match_count": 1,
                        "validation_valid_count": 1,
                        "mean_confidence": 0.82,
                        "run_ids": ["vlm_rollout_metadata_20260622_164507"],
                    },
                },
                "runs": [
                    {
                        "run_id": "vlm_rollout_metadata_20260622_164311",
                        "target_name": "pen",
                        "task_instruction": "Grasp the pen.",
                        "scene_image_path": "results/so101_lab/vlm_rollout_metadata/vlm_rollout_metadata_20260622_164311/scene_images/pen_act_10s_with_vlm_metadata_fps5.png",
                        "scene_observation_path": "results/so101_lab/vlm_rollout_metadata/vlm_rollout_metadata_20260622_164311/scene_observer_runs/scene_observation_20260622_164312/scene_observation.json",
                        "target_visible": True,
                        "target_location": "front center",
                        "confidence": 0.82,
                        "target_name_match": True,
                        "validation_valid": True,
                        "rollout_executed": True,
                        "rollout_returncode": 0,
                        "rollout_finished": True,
                        "episode_saved": True,
                        "hub_push_disabled": True,
                        "slow_loop_warning_detected": False,
                        "fps_override": 5,
                        "episode_time_s_override": 10,
                    },
                    {
                        "run_id": "vlm_rollout_metadata_20260622_164507",
                        "target_name": "white_box",
                        "task_instruction": "Grasp the white box.",
                        "scene_image_path": "results/so101_lab/vlm_rollout_metadata/vlm_rollout_metadata_20260622_164507/scene_images/white_box_act_10s_with_vlm_metadata_fps5.png",
                        "scene_observation_path": "results/so101_lab/vlm_rollout_metadata/vlm_rollout_metadata_20260622_164507/scene_observer_runs/scene_observation_20260622_164510/scene_observation.json",
                        "target_visible": True,
                        "target_location": "front center",
                        "confidence": 0.82,
                        "target_name_match": True,
                        "validation_valid": True,
                        "rollout_executed": True,
                        "rollout_returncode": 0,
                        "rollout_finished": True,
                        "episode_saved": True,
                        "hub_push_disabled": True,
                        "slow_loop_warning_detected": False,
                        "fps_override": 5,
                        "episode_time_s_override": 10,
                    },
                ],
                "comparison_summary_json_path": str(comparison_summary_path),
                "comparison_summary_md_path": str(tmp_path / "comparison_summary.md"),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    output_dir = tmp_path / "research_summary"
    summary = build_so101_vlm_rollout_research_summary_module.write_phase7_research_summary(
        comparison_summary_path,
        output_dir,
    )

    md_path = output_dir / "phase7_research_summary.md"
    json_path = output_dir / "phase7_research_summary.json"

    assert md_path.exists()
    assert json_path.exists()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["vlm_affects_action"] is False
    assert payload["phase"] == "phase7_research_summary"
    assert summary["phase"] == "phase7_research_summary"
    assert summary["act_baseline"] == "state-only"
    assert summary["vlm_role"] == "metadata_only"
    assert summary["vlm_affects_action"] is False
    assert summary["targets"] == ["pen", "white_box"]
    assert summary["successful_runs"] == 2
    assert summary["slow_loop_warning_count"] == 0
    assert summary["comparison_summary_path"] == str(comparison_summary_path)
    assert "state-only" in md_path.read_text(encoding="utf-8")
    assert "metadata" in md_path.read_text(encoding="utf-8")
    assert "Phase 7" in Path("results/so101_lab/vlm/README.md").read_text(encoding="utf-8")


def test_enforce_requested_target_name_preserves_raw_prediction():
    obs = {
        "target_name": "person in blue shirt",
        "target_visible": True,
        "target_location": "front center",
        "distractors": ["white_box"],
        "confidence": 0.42,
        "recommended_action": "approach target from above",
        "risk_notes": ["person blocks target"],
    }

    enforced = so101_vlm_scene_observer_module.enforce_requested_target_name(obs, "white_box")

    assert enforced["original_target_name"] == "person in blue shirt"
    assert enforced["target_name_before_enforcement"] == "person in blue shirt"
    assert enforced["target_name_predicted_raw"] == "person in blue shirt"
    assert enforced["target_name"] == "white_box"
    assert enforced["target_name_predicted"] == "white_box"
    assert enforced["target_name_expected"] == "white_box"
    assert enforced["target_name_enforced"] is True
    assert enforced["target_name_match"] is True

    same_obs = {
        "target_name": "pen",
        "target_visible": True,
        "target_location": "front center",
        "distractors": ["white_box"],
        "confidence": 0.82,
        "recommended_action": "approach target from above",
        "risk_notes": ["target is close to distractor"],
    }
    same_enforced = so101_vlm_scene_observer_module.enforce_requested_target_name(same_obs, "pen")

    assert same_enforced["target_name_predicted_raw"] == "pen"
    assert same_enforced["target_name_predicted"] == "pen"
    assert same_enforced["target_name_enforced"] is False
    assert same_enforced["target_name_match"] is True


def test_build_so101_vlm_batch_eval_config_from_images_cli(tmp_path):
    image_dir = tmp_path / "scene_images"
    image_dir.mkdir()
    for name in [
        "pen_overhead_eval_1_20260622_150000.png",
        "pen_overhead_eval_2_20260622_150100.png",
        "pen_overhead_eval_3_20260622_150200.png",
        "white_box_overhead_eval_1_20260622_150300.png",
        "white_box_overhead_eval_2_20260622_150400.png",
    ]:
        (image_dir / name).write_bytes(b"\x89PNG\r\n\x1a\n")

    output_path = tmp_path / "scene_observer_batch_eval_latest.json"
    subprocess.run(
        [
            "uv",
            "run",
            "scripts/build_so101_vlm_batch_eval_config_from_images.py",
            "--image_dir",
            str(image_dir),
            "--output",
            str(output_path),
            "--targets",
            "pen",
            "white_box",
            "--limit_per_target",
            "2",
        ],
        check=True,
        cwd=Path.cwd(),
    )

    config_payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert config_payload["config_name"] == "scene_observer_batch_eval_latest"
    assert config_payload["vlm_backend"] == "pasaana"
    assert config_payload["default_ollama_endpoint"] == "http://localhost:11434/api/chat"
    assert config_payload["default_vlm_model"] == "llava:latest"
    assert config_payload["ollama_endpoint_env"] == "SO101_VLM_ENDPOINT"
    assert config_payload["vlm_model_env"] == "SO101_VLM_MODEL"
    assert len(config_payload["samples"]) == 4
    assert [sample["target_name"] for sample in config_payload["samples"]] == ["pen", "pen", "white_box", "white_box"]
    assert all(sample["sample_id"] == Path(sample["image_path"]).stem for sample in config_payload["samples"])
    assert config_payload["samples"][0]["task_instruction"] == "Grasp the pen."
    assert config_payload["samples"][2]["task_instruction"] == "Grasp the white box."
    assert config_payload["samples"][0]["image_path"].endswith("pen_overhead_eval_3_20260622_150200.png")
    assert config_payload["samples"][1]["image_path"].endswith("pen_overhead_eval_2_20260622_150100.png")


def test_vlm_scene_observer_batch_eval_dry_run_generates_summary(monkeypatch, tmp_path):
    monkeypatch.setenv("SO101_VLM_ENDPOINT", "http://env-endpoint:11434/api/chat")
    monkeypatch.setenv("SO101_VLM_MODEL", "llava:latest")

    image_dir = tmp_path / "images"
    image_dir.mkdir()
    pen_image = image_dir / "pen_overhead_001.png"
    white_box_image = image_dir / "white_box_overhead_001.png"
    pen_image.write_bytes(b"\x89PNG\r\n\x1a\n")
    white_box_image.write_bytes(b"\x89PNG\r\n\x1a\n")

    config_path = tmp_path / "scene_observer_batch_eval_v1.json"
    config_path.write_text(
        json.dumps(
            {
                "config_name": "scene_observer_batch_eval_v1",
                "vlm_backend": "pasaana",
                "ollama_endpoint_env": "SO101_VLM_ENDPOINT",
                "vlm_model_env": "SO101_VLM_MODEL",
                "default_ollama_endpoint": "http://localhost:11434/api/chat",
                "default_vlm_model": "llava:latest",
                "samples": [
                    {
                        "sample_id": "pen_overhead_001",
                        "task_instruction": "Grasp the pen.",
                        "target_name": "pen",
                        "image_path": str(pen_image),
                    },
                    {
                        "sample_id": "pen_overhead_002",
                        "task_instruction": "Grasp the pen.",
                        "target_name": "pen",
                        "image_path": str(pen_image),
                    },
                    {
                        "sample_id": "white_box_overhead_001",
                        "task_instruction": "Grasp the white box.",
                        "target_name": "white_box",
                        "image_path": str(white_box_image),
                    },
                    {
                        "sample_id": "white_box_overhead_002",
                        "task_instruction": "Grasp the white box.",
                        "target_name": "white_box",
                        "image_path": str(white_box_image),
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    output_dir = tmp_path / "batch_eval"

    def fake_mock_observer(*, task_instruction, target_name, image_path):
        del image_path
        raw_target_name = "pen" if target_name == "pen" else "person in blue shirt"
        return {
            "status": "success",
            "vlm_backend": "mock",
            "task_instruction": task_instruction,
            "target_name": target_name,
            "image": {"image_valid": True},
            "prompt": "prompt",
            "raw_response": json.dumps(
                {
                    "target_name": raw_target_name,
                    "target_visible": True,
                    "target_location": "front center",
                    "distractors": ["white_box"],
                    "confidence": 0.82,
                    "recommended_action": "approach target from above",
                    "risk_notes": ["target is close to distractor"],
                }
            ),
            "mock_response": {
                "target_name": raw_target_name,
                "target_visible": True,
                "target_location": "front center",
                "distractors": ["white_box"],
                "confidence": 0.82,
                "recommended_action": "approach target from above",
                "risk_notes": ["target is close to distractor"],
            },
            "vlm_scene_observation": {
                "target_name": raw_target_name,
                "target_visible": True,
                "target_location": "front center",
                "distractors": ["white_box"],
                "confidence": 0.82,
                "recommended_action": "approach target from above",
                "risk_notes": ["target is close to distractor"],
            },
            "vlm_scene_observation_raw": {
                "target_name": raw_target_name,
                "target_visible": True,
                "target_location": "front center",
                "distractors": ["white_box"],
                "confidence": 0.82,
                "recommended_action": "approach target from above",
                "risk_notes": ["target is close to distractor"],
            },
            "target_name_before_enforcement": raw_target_name,
            "original_target_name": raw_target_name,
            "target_name_predicted_raw": raw_target_name,
            "target_name_predicted": target_name,
            "target_name_enforced": True,
            "target_name_expected": target_name,
            "target_name_match": True,
            "validation": {
                "valid": True,
                "missing_keys": [],
                "type_errors": [],
                "confidence_in_range": True,
                "target_visible_is_bool": True,
                "observation_keys": [
                    "confidence",
                    "distractors",
                    "recommended_action",
                    "risk_notes",
                    "target_location",
                    "target_name",
                    "target_visible",
                ],
            },
            "latency_sec": 0.0,
            "error_message": "",
            "created_at": "2026-06-22T00:00:00",
        }

    monkeypatch.setattr(so101_vlm_scene_observer_module, "run_vlm_scene_observer_with_mock", fake_mock_observer, raising=True)

    exit_code = run_vlm_scene_observer_batch(
        [
            "--config",
            str(config_path),
            "--output_dir",
            str(output_dir),
            "--dry_run",
            "true",
        ]
    )

    assert exit_code == 0
    run_dirs = sorted(output_dir.iterdir())
    assert run_dirs
    run_dir = run_dirs[-1]
    batch_results_path = run_dir / "batch_results.json"
    batch_summary_path = run_dir / "batch_summary.json"
    readme_path = run_dir / "README.md"

    assert batch_results_path.exists()
    assert batch_summary_path.exists()
    assert readme_path.exists()

    batch_results = json.loads(batch_results_path.read_text(encoding="utf-8"))
    batch_summary = json.loads(batch_summary_path.read_text(encoding="utf-8"))

    assert len(batch_results) == 4
    assert batch_summary["total_samples"] == 4
    assert batch_summary["success_count"] == 4
    assert batch_summary["error_count"] == 0
    assert batch_summary["validation_valid_count"] == 4
    assert batch_summary["validation_valid_rate"] == 1.0
    assert batch_summary["target_name_match_count"] == 4
    assert batch_summary["target_name_match_rate"] == 1.0
    assert batch_summary["raw_target_name_match_count"] == 2
    assert batch_summary["raw_target_name_match_rate"] == 0.5
    assert batch_summary["target_name_enforced_count"] == 2
    assert batch_summary["mean_confidence"] == 0.82
    assert batch_summary["targets"]["pen"]["samples"] == 2
    assert batch_summary["targets"]["pen"]["valid"] == 2
    assert batch_summary["targets"]["pen"]["target_name_match"] == 2
    assert batch_summary["targets"]["pen"]["target_name_match_rate"] == 1.0
    assert batch_summary["targets"]["pen"]["raw_target_name_match"] == 2
    assert batch_summary["targets"]["pen"]["raw_target_name_match_rate"] == 1.0
    assert batch_summary["targets"]["pen"]["target_name_enforced_count"] == 0
    assert batch_summary["targets"]["white_box"]["samples"] == 2
    assert batch_summary["targets"]["white_box"]["valid"] == 2
    assert batch_summary["targets"]["white_box"]["target_name_match"] == 2
    assert batch_summary["targets"]["white_box"]["raw_target_name_match"] == 0
    assert batch_summary["targets"]["white_box"]["raw_target_name_match_rate"] == 0.0
    assert batch_summary["targets"]["white_box"]["target_name_enforced_count"] == 2
    assert batch_summary["targets"]["white_box"]["mean_confidence"] == 0.82
    assert batch_results[0]["target_name_predicted_raw"] == "pen"
    assert batch_results[0]["target_name_predicted"] == "pen"
    assert batch_results[0]["target_name_enforced"] is False
    assert batch_results[0]["target_name_match"] is True
    assert batch_results[2]["target_name_predicted_raw"] == "person in blue shirt"
    assert batch_results[2]["target_name_predicted"] == "white_box"
    assert batch_results[2]["target_name_enforced"] is True
    assert batch_results[2]["target_name_match"] is True
    assert "Phase 4" in readme_path.read_text(encoding="utf-8")


def test_vlm_scene_observer_ollama_adapter_handles_invalid_json(monkeypatch, tmp_path):
    def fake_preflight(self):
        return True, ""

    def fake_chat(self, prompt, image_paths):
        del prompt, image_paths
        return {"message": {"content": "{not valid json"}}

    monkeypatch.setattr(OllamaVLMClient, "preflight_check", fake_preflight, raising=True)
    monkeypatch.setattr(OllamaVLMClient, "chat", fake_chat, raising=True)

    valid_image_path = tmp_path / "scene_pen_front.jpg"
    valid_image_path.write_bytes(b"\xff\xd8\xff\xd9")
    result = run_vlm_scene_observer_with_ollama(
        task_instruction="Grasp the pen.",
        target_name="pen",
        image_path=str(valid_image_path),
        ollama_endpoint="http://pasaana:11434/api/chat",
        model="llava",
    )

    assert result["status"] == "error"
    assert result["raw_response"] == "{not valid json"
    assert result["validation"]["valid"] is False
    assert result["validation"]["missing_keys"]
    assert "not valid JSON" in result["error_message"] or "invalid" in result["error_message"].lower()


def test_set_level_metadata_json_is_valid():
    payload = json.loads(
        Path("configs/so101_lab/baselines/simple_arm_only_reach_set_v1.json").read_text(encoding="utf-8")
    )

    assert payload["set_id"] == "simple_arm_only_reach_set_v1"
    assert payload["total_episodes"] == 4
    assert payload["accepted_baseline_count"] == 1
    assert payload["additional_usable_count"] == 3
    assert payload["episodes"][0]["baseline_id"] == "simple_arm_only_reach_135705"
    assert len([episode for episode in payload["episodes"] if episode["status"] == "usable"]) == 3
    assert payload["gripper"]["replay_gripper_action_is_task_objective"] is False
    assert "camera_motion_verified_steps=0" in payload["episodes"][3]["note"]


def test_object_present_set_level_metadata_json_is_valid():
    payload = json.loads(
        Path("configs/so101_lab/baselines/object_present_arm_only_reach_set_v1.json").read_text(encoding="utf-8")
    )

    assert payload["set_id"] == "object_present_arm_only_reach_set_v1"
    assert payload["total_episodes"] == 3
    assert payload["adopted_usable_count"] == 3
    assert all(episode["validation"]["object_present"] is True for episode in payload["episodes"])
    assert payload["gripper"]["replay_gripper_action_is_task_objective"] is False
    assert payload["superseded_runs"][0]["superseded_run"] == "replay-object-present-arm-only-reach-150150-1"
    assert payload["superseded_runs"][0]["superseded_by"] == "replay-object-present-arm-only-reach-150150-2"


def test_object_pregrasp_set_level_metadata_json_is_valid():
    payload = json.loads(
        Path("configs/so101_lab/baselines/object_pregrasp_arm_only_reach_set_v1.json").read_text(encoding="utf-8")
    )

    assert payload["set_id"] == "object_pregrasp_arm_only_reach_set_v1"
    assert payload["total_episodes"] == 3
    assert payload["adopted_usable_count"] == 3
    assert payload["object"]["present"] is True
    assert payload["pre_grasp"]["enabled"] is True
    assert payload["pre_grasp"]["gripper_expected_state"] == "open"
    assert payload["pre_grasp"]["gripper_close_intended"] is False
    assert payload["pre_grasp"]["grasp_intended"] is False
    assert payload["pre_grasp"]["contact_intended"] is False
    assert payload["gripper"]["replay_gripper_action_is_task_objective"] is False
    assert "overhead camera only" in payload["camera"]["note"]


def test_object_grasp_minimal_trial_set_level_metadata_json_is_valid():
    payload = json.loads(
        Path("configs/so101_lab/baselines/object_grasp_minimal_trial_set_v1.json").read_text(encoding="utf-8")
    )

    assert payload["set_id"] == "object_grasp_minimal_trial_set_v1"
    assert payload["status"] == "usable_trial_set"
    assert payload["total_episodes"] == 3
    assert payload["grasp_success_count"] == 3
    assert payload["object"]["present"] is True
    assert payload["grasp"]["enabled"] is True
    assert payload["grasp"]["trial"] is True
    assert payload["grasp"]["gripper_close_intended"] is True
    assert payload["grasp"]["grasp_intended"] is True
    assert payload["grasp"]["hold_briefly_intended"] is True
    assert payload["grasp"]["lift_intended"] is False
    assert payload["grasp"]["place_intended"] is False
    assert payload["camera"]["setup"] == "multi_camera"
    assert payload["camera"]["primary_camera_role"] == "wrist"
    assert payload["camera"]["wrist_camera_index"] == 0
    assert payload["camera"]["overhead_camera_index"] == 1
    assert payload["episodes"][1]["visual_grasp_result"] == "grasp_success"
    assert "white clipping" in payload["episodes"][1]["camera_quality_note"]


def test_object_lift_minimal_trial_set_level_metadata_json_is_valid():
    payload = json.loads(
        Path("configs/so101_lab/baselines/object_lift_minimal_trial_set_v1.json").read_text(encoding="utf-8")
    )

    assert payload["set_id"] == "object_lift_minimal_trial_set_v1"
    assert payload["status"] == "usable_trial_set"
    assert payload["total_episodes"] == 3
    assert payload["adopted_usable_count"] == 3
    assert payload["lift_success_count"] == 2
    assert payload["lift_observed_count"] == 3
    assert payload["object"]["present"] is True
    assert payload["grasp"]["enabled"] is True
    assert payload["grasp"]["trial"] is True
    assert payload["grasp"]["lift_intended"] is True
    assert payload["lift"]["enabled"] is True
    assert payload["lift"]["trial"] is True
    assert payload["lift"]["minimal_lift_intended"] is True
    assert payload["lift"]["lifted_hold_intended"] is True
    assert payload["lift"]["end_lifted_intended"] is True
    assert payload["lift"]["large_translation_intended"] is False
    assert payload["lift"]["place_intended"] is False
    assert payload["lift"]["bin_insertion_intended"] is False
    assert payload["camera"]["setup"] == "multi_camera"
    assert payload["camera"]["primary_camera_role"] == "wrist"
    assert payload["episodes"][0]["visual_lift_result"] == "lift_observed_hold_unverified"
    assert payload["episodes"][1]["visual_lift_result"] == "lift_success"
    assert payload["episodes"][2]["visual_lift_result"] == "lift_success_tilted_hold"


def test_object_place_minimal_trial_set_level_metadata_json_is_valid():
    payload = json.loads(
        Path("configs/so101_lab/baselines/object_place_minimal_trial_set_v1.json").read_text(encoding="utf-8")
    )

    assert payload["set_id"] == "object_place_minimal_trial_set_v1"
    assert payload["status"] == "usable_trial_set"
    assert payload["total_episodes"] == 3
    assert payload["adopted_usable_count"] == 3
    assert payload["place_success_count"] == 1
    assert payload["place_partial_count"] == 2
    assert payload["object"]["present"] is True
    assert payload["grasp"]["enabled"] is True
    assert payload["grasp"]["trial"] is True
    assert payload["grasp"]["place_intended"] is True
    assert payload["lift"]["enabled"] is True
    assert payload["lift"]["trial"] is True
    assert payload["lift"]["minimal_lift_intended"] is True
    assert payload["lift"]["lifted_hold_intended"] is False
    assert payload["place"]["enabled"] is True
    assert payload["place"]["trial"] is True
    assert payload["place"]["minimal_place_intended"] is True
    assert payload["place"]["nearby_place_intended"] is True
    assert payload["place"]["short_transport_intended"] is True
    assert payload["place"]["gripper_open_intended"] is True
    assert payload["place"]["release_intended"] is True
    assert payload["place"]["post_release_hold_intended"] is True
    assert payload["place"]["bin_insertion_intended"] is False
    assert payload["camera"]["setup"] == "multi_camera"
    assert payload["camera"]["primary_camera_role"] == "wrist"
    assert payload["camera"]["mid_replay_capture_enabled"] is True
    assert payload["camera"]["mid_replay_capture_count"] == 3
    assert payload["episodes"][0]["visual_place_result"] == "place_partial_relocation_observed"
    assert payload["episodes"][1]["visual_place_result"] == "place_partial_weak_mid_evidence"
    assert payload["episodes"][2]["visual_place_result"] == "place_success"
    assert "mid replay capture" in payload["camera"]["note"]


def test_build_episode_quality_row_from_baseline_metadata():
    baseline_payload = {
        "baseline_id": "baseline-a",
        "status": "accepted",
        "task_type": "arm_only_reach",
        "task_instruction": "reach slowly",
        "dataset": {"repo_id": "user/dataset-a", "root": "results/dataset-a", "episode": 0},
        "wrapper_run": {"run_id": "run-a", "output_dir": "results/so101_lab/exp/run-a"},
        "gripper": {"intended_use": False},
        "validation": {
            "wrapper_replay_result": "success",
            "wrapper_replay_return_code": 0,
            "motion_verification_status": "passed",
            "overall_status": "success",
            "cleanup_success": True,
        },
        "artifacts": {
            "scene_before": "before.png",
            "scene_after": "after.png",
            "side_by_side": "side.png",
            "diff": "diff.png",
        },
        "operator_note": "baseline note",
    }

    row = build_episode_quality_row_from_baseline(baseline_payload)

    assert row["baseline_id"] == "baseline-a"
    assert row["status"] == "accepted"
    assert row["dataset_repo_id"] == "user/dataset-a"
    assert row["success"] is True
    assert row["replay_arm_only"] is True
    assert row["replay_gripper_action_is_task_objective"] is False
    assert row["scene_before"] == "before.png"
    assert row["operator_note"] == "baseline note"


def test_build_episode_quality_row_from_summary_metadata():
    summary_payload = {
        "run_id": "run-b",
        "output_dir": "results/so101_lab/exp/run-b",
        "success": True,
        "overall_status": "success",
        "motion_verification_status": "passed",
        "replay_return_code": 0,
        "cleanup_success": True,
        "replay_arm_only": True,
        "replay_gripper_action_is_task_objective": False,
        "replay_action_filter_requested": True,
        "replay_action_filter_enforced": False,
        "replay_resolved_dataset_repo_id": "user/dataset-b",
        "replay_resolved_dataset_root": "results/dataset-b",
        "replay_resolved_episode": 3,
        "target_condition_enabled": True,
        "target_label": "pen",
        "target_instruction": "grasp the pen",
        "target_condition_type": "target_label",
        "distractor_labels_json": "[\"eraser\"]",
        "multi_object_scene": True,
        "wrong_object_evaluation": True,
        "target_condition_note": "target grasp metadata",
        "visual_target_grasp_result": "target_lift_success",
        "target_grasp_quality_note": "pen grasp and slight lift confirmed",
        "initial_capture_path": "scene_before.png",
        "final_capture_path": "scene_after.png",
    }
    episode_metadata_payload = {
        "baseline_id": "baseline-b",
        "status": "review",
        "task_type": "arm_only_reach",
        "task_instruction": "reach",
        "operator_note": "check this run",
    }

    row = build_episode_quality_row_from_summary(summary_payload, episode_metadata_payload=episode_metadata_payload)

    assert row["baseline_id"] == "baseline-b"
    assert row["wrapper_run_id"] == "run-b"
    assert row["dataset_repo_id"] == "user/dataset-b"
    assert row["episode"] == 3
    assert row["replay_action_filter_enforced"] is False
    assert row["target_condition_enabled"] is True
    assert row["target_label"] == "pen"
    assert row["distractor_labels_json"] == "[\"eraser\"]"
    assert row["visual_target_grasp_result"] == "target_lift_success"
    assert row["target_grasp_quality_note"] == "pen grasp and slight lift confirmed"
    assert row["operator_note"] == "check this run"


def test_generate_episode_quality_table_marks_object_grasp_trial_set_annotations(tmp_path):
    baseline_dir = tmp_path / "configs" / "so101_lab" / "baselines"
    results_root = tmp_path / "results" / "so101_lab"
    baseline_dir.mkdir(parents=True)
    logs_dir = results_root / "so101_replay_episode" / "replay-object-grasp-minimal-trial-141615-multicam-1" / "logs"
    logs_dir.mkdir(parents=True)

    set_payload = json.loads(
        Path("configs/so101_lab/baselines/object_grasp_minimal_trial_set_v1.json").read_text(encoding="utf-8")
    )
    baseline_payload = {
        "baseline_id": "object_grasp_minimal_trial_141615",
        "status": "accepted",
        "task_type": "object_grasp_minimal_trial",
        "task_instruction": "Move to the visible object, close the gripper to attempt a minimal grasp, and hold briefly.",
        "dataset": {
            "repo_id": "k-uryu/so101-object-grasp-minimal-trial-20260619-141615",
            "root": "results/lerobot_datasets/so101-object-grasp-minimal-trial-20260619-141615",
            "episode": 0,
        },
        "wrapper_run": {
            "run_id": "replay-object-grasp-minimal-trial-141615-multicam-1",
            "output_dir": str(logs_dir.parent),
            "summary_path": str(logs_dir / "summary.json"),
        },
        "gripper": {"intended_use": True},
        "validation": {
            "wrapper_replay_result": "success",
            "wrapper_replay_return_code": 0,
            "motion_verification_status": "passed",
            "overall_status": "success",
            "cleanup_success": True,
        },
        "artifacts": {
            "scene_before": "captures/wrist/scene_before_run.png",
            "scene_after": "captures/wrist/scene_after_run.png",
        },
    }
    summary_payload = {
        "run_id": "replay-object-grasp-minimal-trial-141615-multicam-1",
        "output_dir": str(logs_dir.parent),
        "success": True,
        "overall_status": "success",
        "motion_verification_status": "passed",
        "replay_return_code": 0,
        "cleanup_success": True,
        "replay_arm_only": False,
        "replay_gripper_action_is_task_objective": True,
        "replay_action_filter_requested": False,
        "replay_action_filter_enforced": False,
        "replay_resolved_dataset_repo_id": "k-uryu/so101-object-grasp-minimal-trial-20260619-141615",
        "replay_resolved_dataset_root": "results/lerobot_datasets/so101-object-grasp-minimal-trial-20260619-141615",
        "replay_resolved_episode": 0,
        "camera_setup": "multi_camera",
        "primary_camera_role": "wrist",
        "initial_capture_path": "captures/scene_before_run.png",
        "final_capture_path": "captures/scene_after_run.png",
    }

    (baseline_dir / "object_grasp_minimal_trial_set_v1.json").write_text(json.dumps(set_payload), encoding="utf-8")
    (baseline_dir / "object_grasp_minimal_trial_141615.json").write_text(json.dumps(baseline_payload), encoding="utf-8")
    (logs_dir / "summary.json").write_text(json.dumps(summary_payload), encoding="utf-8")
    (logs_dir / "episode_metadata.json").write_text(
        json.dumps(
            {
                "baseline_id": "object_grasp_minimal_trial_141615",
                "status": "accepted",
                "task_type": "object_grasp_minimal_trial",
                "task_instruction": "Move to the visible object, close the gripper to attempt a minimal grasp, and hold briefly.",
                "operator_note": "物体を挟めており、brief hold できている",
            }
        ),
        encoding="utf-8",
    )

    rows, _, _ = generate_episode_quality_table(baseline_dir=baseline_dir, results_root=results_root)
    row = next(item for item in rows if item["wrapper_run_id"] == "replay-object-grasp-minimal-trial-141615-multicam-1")

    assert row["set_id"] == "object_grasp_minimal_trial_set_v1"
    assert row["set_status"] == "usable_trial_set"
    assert row["grasp_enabled"] is True
    assert row["grasp_trial"] is True
    assert row["gripper_close_intended"] is True
    assert row["grasp_intended"] is True
    assert row["hold_briefly_intended"] is True
    assert row["visual_grasp_result"] == "grasp_success"
    assert "brief hold" in row["operator_note"]


def test_generate_episode_quality_table_marks_object_lift_trial_set_annotations(tmp_path):
    baseline_dir = tmp_path / "configs" / "so101_lab" / "baselines"
    results_root = tmp_path / "results" / "so101_lab"
    baseline_dir.mkdir(parents=True)
    logs_dir = results_root / "so101_replay_episode" / "replay-object-lift-minimal-trial-143659-multicam-1" / "logs"
    logs_dir.mkdir(parents=True)

    set_payload = json.loads(
        Path("configs/so101_lab/baselines/object_lift_minimal_trial_set_v1.json").read_text(encoding="utf-8")
    )
    baseline_payload = {
        "baseline_id": "object_lift_minimal_trial_143659",
        "status": "accepted",
        "task_type": "object_lift_minimal_trial",
        "task_instruction": "Move to the visible object, close the gripper, lift it slightly, and hold it lifted until the episode ends.",
        "dataset": {
            "repo_id": "k-uryu/so101-object-lift-minimal-trial-20260619-143659",
            "root": "results/lerobot_datasets/so101-object-lift-minimal-trial-20260619-143659",
            "episode": 0,
        },
        "wrapper_run": {
            "run_id": "replay-object-lift-minimal-trial-143659-multicam-1",
            "output_dir": str(logs_dir.parent),
            "summary_path": str(logs_dir / "summary.json"),
        },
        "gripper": {"intended_use": True},
        "validation": {
            "wrapper_replay_result": "success",
            "wrapper_replay_return_code": 0,
            "motion_verification_status": "passed",
            "overall_status": "success",
            "cleanup_success": True,
        },
        "artifacts": {
            "scene_before": "captures/wrist/scene_before_run.png",
            "scene_after": "captures/wrist/scene_after_run.png",
        },
    }
    summary_payload = {
        "run_id": "replay-object-lift-minimal-trial-143659-multicam-1",
        "output_dir": str(logs_dir.parent),
        "success": True,
        "overall_status": "success",
        "motion_verification_status": "passed",
        "replay_return_code": 0,
        "cleanup_success": True,
        "replay_arm_only": False,
        "replay_gripper_action_is_task_objective": True,
        "replay_action_filter_requested": False,
        "replay_action_filter_enforced": False,
        "replay_resolved_dataset_repo_id": "k-uryu/so101-object-lift-minimal-trial-20260619-143659",
        "replay_resolved_dataset_root": "results/lerobot_datasets/so101-object-lift-minimal-trial-20260619-143659",
        "replay_resolved_episode": 0,
        "camera_setup": "multi_camera",
        "primary_camera_role": "wrist",
        "initial_capture_path": "captures/scene_before_run.png",
        "final_capture_path": "captures/scene_after_run.png",
    }

    (baseline_dir / "object_lift_minimal_trial_set_v1.json").write_text(json.dumps(set_payload), encoding="utf-8")
    (baseline_dir / "object_lift_minimal_trial_143659.json").write_text(json.dumps(baseline_payload), encoding="utf-8")
    (logs_dir / "summary.json").write_text(json.dumps(summary_payload), encoding="utf-8")
    (logs_dir / "episode_metadata.json").write_text(
        json.dumps(
            {
                "baseline_id": "object_lift_minimal_trial_143659",
                "status": "accepted",
                "task_type": "object_lift_minimal_trial",
                "task_instruction": "Move to the visible object, close the gripper, lift it slightly, and hold it lifted until the episode ends.",
                "operator_note": "実機目視では物体の持ち上げを確認したが、after artifact は下ろした後の状態だったため、持ち上げ状態での brief hold は artifact では確認できない。",
            }
        ),
        encoding="utf-8",
    )

    rows, _, _ = generate_episode_quality_table(baseline_dir=baseline_dir, results_root=results_root)
    row = next(item for item in rows if item["wrapper_run_id"] == "replay-object-lift-minimal-trial-143659-multicam-1")

    assert row["set_id"] == "object_lift_minimal_trial_set_v1"
    assert row["set_status"] == "usable_trial_set"
    assert row["lift_enabled"] is True
    assert row["lift_trial"] is True
    assert row["minimal_lift_intended"] is True
    assert row["lifted_hold_intended"] is True
    assert row["end_lifted_intended"] is True
    assert row["large_translation_intended"] is False
    assert row["place_intended"] is False
    assert row["bin_insertion_intended"] is False
    assert row["visual_lift_result"] == "lift_observed_hold_unverified"
    assert "持ち上げ" in row["lift_quality_note"]
    assert "実機目視" in row["operator_note"]


def test_generate_episode_quality_table_marks_object_place_trial_set_annotations(tmp_path):
    baseline_dir = tmp_path / "configs" / "so101_lab" / "baselines"
    results_root = tmp_path / "results" / "so101_lab"
    baseline_dir.mkdir(parents=True)
    set_payload = json.loads(
        Path("configs/so101_lab/baselines/object_place_minimal_trial_set_v1.json").read_text(encoding="utf-8")
    )
    (baseline_dir / "object_place_minimal_trial_set_v1.json").write_text(json.dumps(set_payload), encoding="utf-8")

    row_specs = [
        (
            "k-uryu/so101-object-place-minimal-trial-20260619-145719",
            "results/lerobot_datasets/so101-object-place-minimal-trial-20260619-145719",
            "replay-object-place-minimal-trial-145719-multicam-mid-1",
            "place_partial_relocation_observed",
        ),
        (
            "k-uryu/so101-object-place-minimal-trial-20260619-151830",
            "results/lerobot_datasets/so101-object-place-minimal-trial-20260619-151830",
            "replay-object-place-minimal-trial-151830-multicam-mid-1",
            "place_partial_weak_mid_evidence",
        ),
        (
            "k-uryu/so101-object-place-minimal-trial-20260619-152437",
            "results/lerobot_datasets/so101-object-place-minimal-trial-20260619-152437",
            "replay-object-place-minimal-trial-152437-multicam-mid-1",
            "place_success",
        ),
    ]

    for repo_id, dataset_root, run_id, visual_result in row_specs:
        logs_dir = results_root / "so101_replay_episode" / run_id / "logs"
        logs_dir.mkdir(parents=True)
        baseline_payload = {
            "baseline_id": f"object_place_minimal_trial_{run_id}",
            "status": "accepted",
            "task_type": "object_place_minimal_trial",
            "task_instruction": "Move to the visible object, close the gripper, lift it only slightly, move it a short distance nearby, place it down, open the gripper, and hold briefly after release.",
            "dataset": {"repo_id": repo_id, "root": dataset_root, "episode": 0},
            "wrapper_run": {
                "run_id": run_id,
                "output_dir": str(logs_dir.parent),
                "summary_path": str(logs_dir / "summary.json"),
            },
            "gripper": {"intended_use": True},
            "validation": {
                "wrapper_replay_result": "success",
                "wrapper_replay_return_code": 0,
                "motion_verification_status": "passed",
                "overall_status": "success",
                "cleanup_success": True,
            },
            "artifacts": {
                "scene_before": "captures/wrist/scene_before_run.png",
                "scene_after": "captures/wrist/scene_after_run.png",
            },
        }
        summary_payload = {
            "run_id": run_id,
            "output_dir": str(logs_dir.parent),
            "success": True,
            "overall_status": "success",
            "motion_verification_status": "passed",
            "replay_return_code": 0,
            "cleanup_success": True,
            "replay_arm_only": False,
            "replay_gripper_action_is_task_objective": True,
            "replay_action_filter_requested": False,
            "replay_action_filter_enforced": False,
            "replay_resolved_dataset_repo_id": repo_id,
            "replay_resolved_dataset_root": dataset_root,
            "replay_resolved_episode": 0,
            "camera_setup": "multi_camera",
            "primary_camera_role": "wrist",
            "initial_capture_path": "captures/scene_before_run.png",
            "final_capture_path": "captures/scene_after_run.png",
        }
        (baseline_dir / f"{run_id}.json").write_text(json.dumps(baseline_payload), encoding="utf-8")
        (logs_dir / "summary.json").write_text(json.dumps(summary_payload), encoding="utf-8")
        (logs_dir / "episode_metadata.json").write_text(
            json.dumps(
                {
                    "baseline_id": f"object_place_minimal_trial_{run_id}",
                    "status": "accepted",
                    "task_type": "object_place_minimal_trial",
                    "task_instruction": "Move to the visible object, close the gripper, lift it only slightly, move it a short distance nearby, place it down, open the gripper, and hold briefly after release.",
                    "operator_note": f"{visual_result} の trial",
                }
            ),
            encoding="utf-8",
        )

    rows, _, _ = generate_episode_quality_table(baseline_dir=baseline_dir, results_root=results_root)

    place_rows = [row for row in rows if row["set_id"] == "object_place_minimal_trial_set_v1"]
    assert len(place_rows) == 3
    assert {row["visual_place_result"] for row in place_rows} == {
        "place_partial_relocation_observed",
        "place_partial_weak_mid_evidence",
        "place_success",
    }
    assert all(row["place_enabled"] is True for row in place_rows)
    assert all(row["place_trial"] is True for row in place_rows)
    assert all(row["minimal_place_intended"] is True for row in place_rows)
    assert all(row["nearby_place_intended"] is True for row in place_rows)
    assert all(row["short_transport_intended"] is True for row in place_rows)
    assert all(row["gripper_open_intended"] is True for row in place_rows)
    assert all(row["release_intended"] is True for row in place_rows)
    assert all(row["post_release_hold_intended"] is True for row in place_rows)
    assert all(row["bin_insertion_intended"] is False for row in place_rows)
    assert all(row["large_translation_intended"] is False for row in place_rows)


def test_build_episode_quality_row_handles_missing_fields():
    row = build_episode_quality_row_from_summary({})

    assert set(row.keys()) == set(EPISODE_QUALITY_TABLE_COLUMNS)
    assert row["baseline_id"] == ""
    assert row["success"] == ""
    assert row["operator_note"] == ""


def test_generate_episode_quality_table_writes_csv_and_json(tmp_path):
    baseline_dir = tmp_path / "configs" / "so101_lab" / "baselines"
    results_root = tmp_path / "results" / "so101_lab"
    baseline_dir.mkdir(parents=True)
    run_dir = results_root / "so101_replay_episode" / "run-a" / "logs"
    run_dir.mkdir(parents=True)

    baseline_payload = {
        "baseline_id": "baseline-a",
        "status": "accepted",
        "task_type": "arm_only_reach",
        "task_instruction": "reach slowly",
        "dataset": {"repo_id": "user/dataset-a", "root": "results/dataset-a", "episode": 0},
        "wrapper_run": {
            "run_id": "run-a",
            "output_dir": str(run_dir.parent),
            "summary_path": str(run_dir / "summary.json"),
        },
        "gripper": {"intended_use": False},
        "validation": {"wrapper_replay_result": "success"},
        "operator_note": "accepted baseline",
    }
    summary_payload = {
        "run_id": "run-a",
        "output_dir": str(run_dir.parent),
        "success": True,
        "overall_status": "success",
        "motion_verification_status": "passed",
        "replay_return_code": 0,
        "cleanup_success": True,
        "replay_arm_only": True,
        "replay_gripper_action_is_task_objective": False,
        "replay_action_filter_requested": True,
        "replay_action_filter_enforced": False,
        "replay_resolved_dataset_repo_id": "user/dataset-a",
        "replay_resolved_dataset_root": "results/dataset-a",
        "replay_resolved_episode": 0,
        "initial_capture_path": "before.png",
        "final_capture_path": "after.png",
    }

    (baseline_dir / "baseline-a.json").write_text(json.dumps(baseline_payload), encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps(summary_payload), encoding="utf-8")

    set_payload = {
        "set_id": "simple_arm_only_reach_set_v1",
        "status": "usable",
        "episodes": [
            {
                "dataset_repo_id": "user/dataset-a",
                "dataset_root": "results/dataset-a",
                "episode": 0,
                "wrapper_run_id": "run-a",
            }
        ],
    }

    (baseline_dir / "set.json").write_text(json.dumps(set_payload), encoding="utf-8")

    rows, csv_path, json_path = generate_episode_quality_table(
        baseline_dir=baseline_dir,
        results_root=results_root,
    )

    assert csv_path.exists()
    assert json_path.exists()
    assert rows

    csv_rows = list(csv.DictReader(csv_path.open(encoding="utf-8", newline="")))
    json_rows = json.loads(json_path.read_text(encoding="utf-8"))

    assert csv_rows[0]["baseline_id"] == "baseline-a"
    assert json_rows[0]["baseline_id"] == "baseline-a"
    assert json_rows[0]["status"] == "accepted"
    assert json_rows[0]["set_id"] == "simple_arm_only_reach_set_v1"
    assert json_rows[0]["set_status"] == "usable"


def test_generate_episode_quality_table_includes_target_condition_annotations(tmp_path):
    baseline_dir = tmp_path / "configs" / "so101_lab" / "baselines"
    results_root = tmp_path / "results" / "so101_lab"
    baseline_dir.mkdir(parents=True)
    logs_dir = results_root / "so101_replay_episode" / "replay-object-target-grasp-pen-163116-multicam-frac-safe-1" / "logs"
    logs_dir.mkdir(parents=True)

    baseline_payload = {
        "baseline_id": "object_target_grasp_pen_163116",
        "status": "accepted",
        "task_type": "object_target_grasp",
        "task_instruction": "grasp the pen",
        "dataset": {
            "repo_id": "k-uryu/so101-object-target-grasp-pen-trial-20260619-163116",
            "root": "results/lerobot_datasets/so101-object-target-grasp-pen-trial-20260619-163116",
            "episode": 0,
        },
        "wrapper_run": {
            "run_id": "replay-object-target-grasp-pen-163116-multicam-frac-safe-1",
            "output_dir": str(logs_dir.parent),
            "summary_path": str(logs_dir / "summary.json"),
        },
        "validation": {"wrapper_replay_result": "success"},
        "operator_note": "target grasp dataset entry",
    }
    summary_payload = {
        "run_id": "replay-object-target-grasp-pen-163116-multicam-frac-safe-1",
        "output_dir": str(logs_dir.parent),
        "success": True,
        "overall_status": "success",
        "motion_verification_status": "passed",
        "replay_return_code": 0,
        "cleanup_success": True,
        "replay_resolved_dataset_repo_id": "k-uryu/so101-object-target-grasp-pen-trial-20260619-163116",
        "replay_resolved_dataset_root": "results/lerobot_datasets/so101-object-target-grasp-pen-trial-20260619-163116",
        "replay_resolved_episode": 0,
        "target_condition_enabled": True,
        "target_label": "pen",
        "target_instruction": "grasp the pen",
        "target_condition_type": "target_label",
        "distractor_labels_json": "[\"eraser\"]",
        "multi_object_scene": True,
        "wrong_object_evaluation": True,
        "target_condition_note": "The robot should grasp the specified target object, pen, and avoid grasping the distractor object.",
        "visual_target_grasp_result": "",
        "target_grasp_quality_note": "",
        "initial_capture_path": "before.png",
        "final_capture_path": "after.png",
    }
    episode_metadata_payload = {
        "baseline_id": "object_target_grasp_pen_163116",
        "status": "accepted",
        "task_type": "object_target_grasp",
        "task_instruction": "grasp the pen",
        "target_condition_enabled": True,
        "target_label": "pen",
        "target_instruction": "grasp the pen",
        "target_condition_type": "target_label",
        "distractor_labels_json": "[\"eraser\"]",
        "multi_object_scene": True,
        "wrong_object_evaluation": True,
        "target_condition_note": "The robot should grasp the specified target object, pen, and avoid grasping the distractor object.",
        "visual_target_grasp_result": "target_lift_success",
        "target_grasp_quality_note": "target の pen を掴み、少し持ち上げることを確認。distractor の eraser は掴んでいない。fractional mid replay capture により、grasp / lift の evidence が改善された。",
        "operator_note": "target grasp metadata",
    }

    (baseline_dir / "object-target-grasp.json").write_text(json.dumps(baseline_payload), encoding="utf-8")
    (logs_dir / "summary.json").write_text(json.dumps(summary_payload), encoding="utf-8")
    (logs_dir / "episode_metadata.json").write_text(json.dumps(episode_metadata_payload), encoding="utf-8")

    rows, csv_path, json_path = generate_episode_quality_table(
        baseline_dir=baseline_dir,
        results_root=results_root,
    )

    assert csv_path.exists()
    assert json_path.exists()
    row = next(item for item in rows if item["wrapper_run_id"] == "replay-object-target-grasp-pen-163116-multicam-frac-safe-1")
    assert row["task_type"] == "object_target_grasp"
    assert row["target_condition_enabled"] is True
    assert row["target_label"] == "pen"
    assert row["distractor_labels_json"] == "[\"eraser\"]"
    assert row["visual_target_grasp_result"] == "target_lift_success"
    assert "fractional mid replay capture" in row["target_grasp_quality_note"]
    csv_rows = list(csv.DictReader(csv_path.open(encoding="utf-8", newline="")))
    json_rows = json.loads(json_path.read_text(encoding="utf-8"))
    assert csv_rows[0]["target_label"] == "pen"
    assert json_rows[0]["target_label"] == "pen"


def test_generate_episode_quality_table_marks_object_target_grasp_10demo_set(tmp_path):
    baseline_dir = Path("configs/so101_lab/baselines")
    results_root = Path("results/so101_lab")

    rows, _, _ = generate_episode_quality_table(baseline_dir=baseline_dir, results_root=results_root)
    demo_rows = [row for row in rows if row["set_id"] == "object_target_grasp_v1_10demo_set"]

    assert len(demo_rows) == 10
    assert sum(1 for row in demo_rows if row["target_label"] == "pen") == 5
    assert sum(1 for row in demo_rows if row["target_label"] == "white_box") == 5
    assert all(row["visual_target_grasp_result"] == "target_lift_success" for row in demo_rows)

    eraser_row = next(row for row in demo_rows if row["wrapper_run_id"] == "replay-object-target-grasp-eraser-172344-multicam-frac-safe-1")
    assert eraser_row["target_label"] == "white_box"
    assert eraser_row["distractor_labels_json"] == "[\"pen\"]"
    assert "eraser" in eraser_row["target_grasp_quality_note"]

    release_pen_row = next(row for row in demo_rows if row["wrapper_run_id"] == "replay-object-target-grasp-pen-174823-multicam-frac-safe-1")
    release_white_row = next(row for row in demo_rows if row["wrapper_run_id"] == "replay-object-target-grasp-white-box-180017-multicam-frac-safe-1")
    assert "release/drop" in release_pen_row["target_grasp_quality_note"]
    assert "release/drop" in release_white_row["target_grasp_quality_note"]


def test_generate_episode_quality_table_includes_accepted_baseline_first(tmp_path):
    baseline_dir = tmp_path / "configs" / "so101_lab" / "baselines"
    results_root = tmp_path / "results" / "so101_lab"
    baseline_dir.mkdir(parents=True)
    orphan_logs = results_root / "so101_replay_episode" / "run-z" / "logs"
    orphan_logs.mkdir(parents=True)

    accepted_payload = {
        "baseline_id": "baseline-accepted",
        "status": "accepted",
        "task_type": "arm_only_reach",
        "task_instruction": "accepted baseline",
        "dataset": {"repo_id": "user/accepted", "root": "results/accepted", "episode": 0},
        "wrapper_run": {"run_id": "run-accepted", "output_dir": "results/accepted-run"},
    }
    orphan_summary = {
        "run_id": "run-z",
        "output_dir": str(orphan_logs.parent),
        "success": False,
        "overall_status": "error",
    }

    (baseline_dir / "accepted.json").write_text(json.dumps(accepted_payload), encoding="utf-8")
    (orphan_logs / "summary.json").write_text(json.dumps(orphan_summary), encoding="utf-8")

    rows, _, _ = generate_episode_quality_table(baseline_dir=baseline_dir, results_root=results_root)

    assert rows[0]["baseline_id"] == "baseline-accepted"


def test_generate_episode_quality_table_marks_superseded_run(tmp_path):
    baseline_dir = tmp_path / "configs" / "so101_lab" / "baselines"
    results_root = tmp_path / "results" / "so101_lab"
    baseline_dir.mkdir(parents=True)
    adopted_logs = results_root / "so101_replay_episode" / "replay-object-present-arm-only-reach-150150-2" / "logs"
    superseded_logs = results_root / "so101_replay_episode" / "replay-object-present-arm-only-reach-150150-1" / "logs"
    adopted_logs.mkdir(parents=True)
    superseded_logs.mkdir(parents=True)

    set_payload = {
        "set_id": "object_present_arm_only_reach_set_v1",
        "status": "usable",
        "task_type": "object_present_arm_only_reach",
        "task_instruction": "reach visible object without touching",
        "gripper": {
            "replay_arm_only": True,
            "replay_gripper_action_is_task_objective": False,
            "replay_action_filter_requested": True,
            "replay_action_filter_enforced": False,
        },
        "episodes": [
            {
                "dataset_repo_id": "user/object-dataset",
                "dataset_root": "results/object-dataset",
                "episode": 0,
                "wrapper_run_id": "replay-object-present-arm-only-reach-150150-2",
                "status": "usable",
            }
        ],
        "superseded_runs": [
            {
                "dataset_repo_id": "user/object-dataset",
                "dataset_root": "results/object-dataset",
                "episode": 0,
                "superseded_run": "replay-object-present-arm-only-reach-150150-1",
                "superseded_by": "replay-object-present-arm-only-reach-150150-2",
                "reason": "object_present=false in the first wrapper run",
            }
        ],
    }
    adopted_summary = {
        "run_id": "replay-object-present-arm-only-reach-150150-2",
        "output_dir": str(adopted_logs.parent),
        "success": True,
        "overall_status": "success",
        "motion_verification_status": "passed",
        "replay_return_code": 0,
        "cleanup_success": True,
        "replay_resolved_dataset_repo_id": "user/object-dataset",
        "replay_resolved_dataset_root": "results/object-dataset",
        "replay_resolved_episode": 0,
    }
    superseded_summary = {
        "run_id": "replay-object-present-arm-only-reach-150150-1",
        "output_dir": str(superseded_logs.parent),
        "success": True,
        "overall_status": "success",
        "motion_verification_status": "passed",
        "replay_return_code": 0,
        "cleanup_success": True,
        "replay_resolved_dataset_repo_id": "user/object-dataset",
        "replay_resolved_dataset_root": "results/object-dataset",
        "replay_resolved_episode": 0,
    }

    (baseline_dir / "object-set.json").write_text(json.dumps(set_payload), encoding="utf-8")
    (adopted_logs / "summary.json").write_text(json.dumps(adopted_summary), encoding="utf-8")
    (superseded_logs / "summary.json").write_text(json.dumps(superseded_summary), encoding="utf-8")

    rows, _, _ = generate_episode_quality_table(baseline_dir=baseline_dir, results_root=results_root)

    adopted_row = next(row for row in rows if row["wrapper_run_id"] == "replay-object-present-arm-only-reach-150150-2")
    superseded_row = next(row for row in rows if row["wrapper_run_id"] == "replay-object-present-arm-only-reach-150150-1")

    assert adopted_row["set_id"] == "object_present_arm_only_reach_set_v1"
    assert adopted_row["set_status"] == "usable"
    assert superseded_row["status"] == "superseded"
    assert superseded_row["superseded_by"] == "replay-object-present-arm-only-reach-150150-2"
    assert "object_present=false" in superseded_row["superseded_reason"]


def test_generate_episode_quality_table_marks_object_pregrasp_set_annotations(tmp_path):
    baseline_dir = tmp_path / "configs" / "so101_lab" / "baselines"
    results_root = tmp_path / "results" / "so101_lab"
    baseline_dir.mkdir(parents=True)
    logs_dir = results_root / "so101_replay_episode" / "replay-object-pregrasp-arm-only-reach-154528-1" / "logs"
    logs_dir.mkdir(parents=True)

    set_payload = {
        "set_id": "object_pregrasp_arm_only_reach_set_v1",
        "status": "usable",
        "task_type": "object_pregrasp_arm_only_reach",
        "task_instruction": "Move the open gripper to a pre-grasp pose near the visible object without touching, grasping, or closing the gripper, then hold the final pose.",
        "object": {
            "present": True,
        },
        "pre_grasp": {
            "enabled": True,
            "gripper_expected_state": "open",
            "gripper_close_intended": False,
            "grasp_intended": False,
            "contact_intended": False,
        },
        "gripper": {
            "replay_arm_only": True,
            "replay_gripper_action_is_task_objective": False,
            "replay_action_filter_requested": True,
            "replay_action_filter_enforced": False,
        },
        "episodes": [
            {
                "dataset_repo_id": "user/object-pregrasp-dataset",
                "dataset_root": "results/object-pregrasp-dataset",
                "episode": 0,
                "wrapper_run_id": "replay-object-pregrasp-arm-only-reach-154528-1",
                "status": "usable",
            }
        ],
    }
    summary_payload = {
        "run_id": "replay-object-pregrasp-arm-only-reach-154528-1",
        "output_dir": str(logs_dir.parent),
        "success": True,
        "overall_status": "success",
        "motion_verification_status": "passed",
        "replay_return_code": 0,
        "cleanup_success": True,
        "replay_resolved_dataset_repo_id": "user/object-pregrasp-dataset",
        "replay_resolved_dataset_root": "results/object-pregrasp-dataset",
        "replay_resolved_episode": 0,
    }

    (baseline_dir / "object-pregrasp-set.json").write_text(json.dumps(set_payload), encoding="utf-8")
    (logs_dir / "summary.json").write_text(json.dumps(summary_payload), encoding="utf-8")

    rows, _, _ = generate_episode_quality_table(baseline_dir=baseline_dir, results_root=results_root)
    row = next(item for item in rows if item["wrapper_run_id"] == "replay-object-pregrasp-arm-only-reach-154528-1")

    assert row["set_id"] == "object_pregrasp_arm_only_reach_set_v1"
    assert row["set_status"] == "usable"
    assert row["pre_grasp_enabled"] is True
    assert row["pre_grasp_gripper_expected_state"] == "open"
    assert row["pre_grasp_gripper_close_intended"] is False
    assert row["pre_grasp_grasp_intended"] is False
    assert row["pre_grasp_contact_intended"] is False


def test_generate_merged_dataset_prep_plan_dry_run(tmp_path):
    assert Path("configs/so101_lab/datasets/object_target_grasp_v1_10demo_merged_dataset_plan.json").exists()
    assert Path("scripts/prepare_so101_merged_dataset.py").exists()
    _, json_path, md_path, readme_path = generate_so101_merged_dataset_prep(output_dir=tmp_path / "merged_dataset_prep")
    plan = json.loads(json_path.read_text(encoding="utf-8"))
    readme_text = readme_path.read_text(encoding="utf-8")

    assert json_path.exists()
    assert md_path.exists()
    assert readme_path.exists()
    assert plan["plan_name"] == "object_target_grasp_v1_10demo_merged_dataset_plan"
    assert plan["set_name"] == "object_target_grasp_v1_10demo_set"
    assert plan["dry_run_only"] is True
    assert plan["train_count"] == 8
    assert plan["val_count"] == 2
    assert plan["target_balance"] == {"pen": 5, "white_box": 5}
    assert len(plan["episode_index_mapping"]) == 10
    assert plan["episode_index_mapping"][0]["merged_episode_index"] == 0
    assert plan["episode_index_mapping"][-1]["merged_episode_index"] == 9
    assert len(plan["source_runs"]) == 10
    assert len(plan["source_datasets"]) == 10
    assert len(plan["dry_run_checks"]) == 10
    assert all(check["merged_episode_index_deterministic"] is True for check in plan["dry_run_checks"])
    assert all(check["train_val_split_preserved"] is True for check in plan["dry_run_checks"])
    assert plan["not_training_statement"].startswith("This is not full training")
    assert plan["not_hardware_statement"].startswith("This does not move the robot")
    assert "dry-run" in readme_text
    assert "merged dataset preparation" in readme_text


def test_generate_merged_dataset_prep_export_writes_dataset_and_validation(tmp_path):
    _, _, _, _ = generate_so101_merged_dataset_prep(output_dir=tmp_path / "merged_dataset_prep", export=True)

    merged_root = Path("results/lerobot_datasets/so101-object-target-grasp-v1-10demo-merged")
    validation_path = Path("results/so101_lab/merged_dataset_prep/object_target_grasp_v1_10demo_merged_dataset_export_validation.json")
    plan_path = merged_root / "meta" / "merged_dataset_plan.json"

    assert (merged_root / "data/chunk-000/file-000.parquet").exists()
    assert (merged_root / "meta/info.json").exists()
    assert (merged_root / "meta/tasks.parquet").exists()
    assert (merged_root / "meta/episodes/chunk-000/file-000.parquet").exists()
    assert (merged_root / "meta/stats.json").exists()
    assert validation_path.exists()
    assert plan_path.exists()

    info = json.loads((merged_root / "meta/info.json").read_text(encoding="utf-8"))
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    merged_data = pq.read_table(merged_root / "data/chunk-000/file-000.parquet")
    merged_episodes = pq.read_table(merged_root / "meta/episodes/chunk-000/file-000.parquet")
    merged_tasks = pq.read_table(merged_root / "meta/tasks.parquet")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))

    assert info["total_episodes"] == 10
    assert info["total_frames"] == 6600
    assert info["total_tasks"] == 10
    assert validation["info_total_episodes"] == 10
    assert validation["data_unique_episode_indices"] == 10
    assert validation["episodes_row_count"] == 10
    assert validation["episodes_unique_episode_indices"] == 10
    assert validation["validation_passed"] is True
    assert validation["merged_data_parquet_exists"] is True
    assert validation["merged_episodes_parquet_exists"] is True
    assert validation["merged_tasks_parquet_exists"] is True
    assert validation["merged_info_json_exists"] is True
    assert validation["merged_stats_json_exists"] is True
    assert validation["has_observation_state"] is True
    assert validation["has_observation_environment_state"] is True
    assert validation["environment_state_copied_from_observation_state"] is True
    assert validation["act_state_input_compatible"] is True
    assert merged_data.num_rows == 6600
    assert len(set(merged_data.column("episode_index").to_pylist())) == 10
    assert "observation.environment_state" in merged_data.column_names
    assert merged_data.column("observation.state").to_pylist() == merged_data.column("observation.environment_state").to_pylist()
    assert merged_episodes.num_rows == 10
    assert len(set(merged_episodes.column("episode_index").to_pylist())) == 10
    assert any(name.startswith("stats/observation.environment_state") for name in merged_episodes.column_names)
    assert merged_tasks.num_rows == 10
    assert plan["export_status"] == "success"
    assert plan["exported_data_parquet"].endswith("data/chunk-000/file-000.parquet")
    assert plan["exported_episodes_parquet"].endswith("meta/episodes/chunk-000/file-000.parquet")
    assert plan["exported_tasks_parquet"].endswith("meta/tasks.parquet")
    assert plan["exported_info_json"].endswith("meta/info.json")


def test_phase24_grounded_dry_run_helpers_and_outputs(tmp_path):
    assert Path("scripts/run_so101_vlm_grounded_dry_run.py").exists()
    assert Path("configs/so101_lab/target_condition/target_names_v1.json").exists()
    assert "Text-Grounded Dry-Run" in Path("results/so101_lab/vlm/README.md").read_text(encoding="utf-8")

    left_front = so101_vlm_grounded_dry_run_impl.parse_target_location_to_grid("left front")
    front_center = so101_vlm_grounded_dry_run_impl.parse_target_location_to_grid("front center")
    right = so101_vlm_grounded_dry_run_impl.parse_target_location_to_grid("right")
    unknown = so101_vlm_grounded_dry_run_impl.parse_target_location_to_grid("unknown")

    assert left_front["x"] < 0
    assert left_front["y"] > 0
    assert front_center["x"] == 0.0
    assert front_center["y"] > 0
    assert right["x"] > 0
    assert unknown["x"] == 0.0
    assert unknown["y"] == 0.0

    assert so101_vlm_grounded_dry_run_impl.normalize_grounded_target_name("pen") == "pen"
    assert so101_vlm_grounded_dry_run_impl.normalize_grounded_target_name("black pen") == "pen"
    assert so101_vlm_grounded_dry_run_impl.normalize_grounded_target_name("white box") == "white_box"
    assert so101_vlm_grounded_dry_run_impl.normalize_grounded_target_name("box") == "white_box"
    assert so101_vlm_grounded_dry_run_impl.normalize_grounded_target_name("eraser") == "white_box"
    assert so101_vlm_grounded_dry_run_impl.normalize_grounded_target_name("unknown") == "unknown"

    assert so101_vlm_grounded_dry_run_impl.select_primitive_from_grounded_target(
        target_visible=False,
        confidence=0.9,
        instruction_target_match=True,
        target_grid={"x": 0.0, "y": 0.0},
        confidence_threshold=0.6,
    ) == "reobserve_or_stop"
    assert so101_vlm_grounded_dry_run_impl.select_primitive_from_grounded_target(
        target_visible=True,
        confidence=0.5,
        instruction_target_match=True,
        target_grid={"x": 0.0, "y": 0.0},
        confidence_threshold=0.6,
    ) == "stop_low_confidence"
    assert so101_vlm_grounded_dry_run_impl.select_primitive_from_grounded_target(
        target_visible=True,
        confidence=0.9,
        instruction_target_match=False,
        target_grid={"x": 0.0, "y": 0.0},
        confidence_threshold=0.6,
    ) == "stop_instruction_target_mismatch"
    assert so101_vlm_grounded_dry_run_impl.infer_instruction_target_match("penを取って", "pen") is True
    assert so101_vlm_grounded_dry_run_impl.infer_instruction_target_match("白い箱を掴んで", "white_box") is True
    assert so101_vlm_grounded_dry_run_impl.infer_instruction_target_match("penを取って", "white_box") is False
    assert so101_vlm_grounded_dry_run_impl.infer_instruction_target_match("左側の物体を取って", "pen") == "ambiguous"

    summary, summary_path, markdown_path = run_so101_vlm_grounded_dry_run_module.run_so101_vlm_grounded_dry_run(
        instruction="left front の pen を取って",
        target_name="pen",
        max_steps=5,
        confidence_threshold=0.6,
        log_dir=tmp_path / "vlm_grounded_dry_run",
    )

    assert summary_path.exists()
    assert markdown_path.exists()
    assert summary["instruction"] == "left front の pen を取って"
    assert summary["normalized_target_name"] == "pen"
    assert summary["target_name_match"] is True
    assert summary["instruction_target_match"] is True
    assert summary["final_selected_primitive"] in {"move_left_small", "move_forward_small", "centered_candidate", "move_right_small", "move_back_small"}
    assert summary["dry_run"] is True
    assert summary["executed"] is False
    assert summary["steps_evaluated"] >= 1
    assert summary["primitive_sequence"]
    run_dir = Path(summary["run_dir"])
    assert (run_dir / "metadata.json").exists()
    assert (run_dir / "steps.jsonl").exists()
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["instruction"] == "left front の pen を取って"
    assert metadata["dry_run"] is True
    assert metadata["executed"] is False
    assert isinstance(metadata["steps"], list) and metadata["steps"]
    assert metadata["steps"][0]["selected_primitive"] in {
        "move_left_small",
        "move_forward_small",
        "move_right_small",
        "move_back_small",
        "centered_candidate",
        "reobserve_or_stop",
        "stop_low_confidence",
        "stop_instruction_target_mismatch",
    }


def test_phase24_vlm_primitive_reach_json_preset_validation(tmp_path):
    assert Path("scripts/run_so101_vlm_primitive_reach.py").exists()
    assert Path("src/lerobot/research/so101_vlm_primitive_motion.py").exists()
    preset_path = Path("configs/so101_lab/vlm_primitive/primitive_motor_presets.json")
    assert preset_path.exists()
    assert "Phase 4 - VLM-grounded Primitive Reach" in Path("results/so101_lab/vlm/README.md").read_text(encoding="utf-8")

    preset_payload = so101_vlm_primitive_motion_module.load_primitive_motor_presets(preset_path)
    assert preset_payload["version"] == "v1_human_motor_delta"
    assert preset_payload["units"] == "motor_position_delta"
    assert preset_payload["presets"]["move_left_small"]["enabled"] is False
    assert preset_payload["presets"]["move_left_small"]["repeat"] == 1
    assert preset_payload["presets"]["move_left_small"]["settle_s"] == 0.25
    assert preset_payload["presets"]["move_left_small"]["deltas"] == [{"motor": "shoulder_pan", "delta": -10.0}]
    assert so101_vlm_primitive_motion_module.get_primitive_motor_preset(preset_payload, "missing") is None

    enabled_preset_path = tmp_path / "enabled_presets.json"
    enabled_payload = json.loads(preset_path.read_text(encoding="utf-8"))
    enabled_payload["presets"]["move_left_small"]["enabled"] = True
    enabled_preset_path.write_text(json.dumps(enabled_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    enabled_loaded = so101_vlm_primitive_motion_module.load_primitive_motor_presets(enabled_preset_path)
    assert enabled_loaded["presets"]["move_left_small"]["enabled"] is True

    invalid_repeat_path = tmp_path / "invalid_repeat.json"
    invalid_repeat_payload = json.loads(preset_path.read_text(encoding="utf-8"))
    invalid_repeat_payload["presets"]["move_left_small"]["repeat"] = 0
    invalid_repeat_path.write_text(json.dumps(invalid_repeat_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="repeat must be within 1..20"):
        so101_vlm_primitive_motion_module.load_primitive_motor_presets(invalid_repeat_path)

    invalid_settle_path = tmp_path / "invalid_settle.json"
    invalid_settle_payload = json.loads(preset_path.read_text(encoding="utf-8"))
    invalid_settle_payload["presets"]["move_left_small"]["settle_s"] = 3.0
    invalid_settle_path.write_text(json.dumps(invalid_settle_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="settle_s must be within 0.0..2.0"):
        so101_vlm_primitive_motion_module.load_primitive_motor_presets(invalid_settle_path)

    invalid_motor_path = tmp_path / "invalid_motor.json"
    invalid_motor_payload = json.loads(preset_path.read_text(encoding="utf-8"))
    invalid_motor_payload["presets"]["move_left_small"]["deltas"][0]["motor"] = "unknown_motor"
    invalid_motor_path.write_text(json.dumps(invalid_motor_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported motor"):
        so101_vlm_primitive_motion_module.load_primitive_motor_presets(invalid_motor_path)


def test_phase24_vlm_primitive_reach_preset_execution_modes(tmp_path, monkeypatch):
    assert "Phase 4 - VLM-grounded Primitive Reach" in Path("results/so101_lab/vlm/README.md").read_text(encoding="utf-8")

    grounding_summary = {
        "phase": "grounded_dry_run",
        "instruction": "penを取って",
        "requested_target_name": "pen",
        "raw_target_name": "pen",
        "normalized_target_name": "pen",
        "target_name_match": True,
        "instruction_target_match": True,
        "instruction_target_expected": "pen",
        "target_visible": True,
        "confidence": 0.82,
        "target_location": "left front",
        "target_grid": {"x": -1.0, "y": 1.0, "x_label": "left", "y_label": "front"},
        "max_steps": 5,
        "confidence_threshold": 0.6,
        "steps_evaluated": 2,
        "final_selected_primitive": "centered_candidate",
        "primitive_sequence": ["move_left_small", "centered_candidate"],
        "target_reached_candidate": True,
        "completed": True,
        "dry_run": True,
        "executed": False,
    }
    grounding_summary_path = tmp_path / "grounding" / "summary.json"
    grounding_summary_path.parent.mkdir(parents=True, exist_ok=True)
    grounding_summary_path.write_text(json.dumps(grounding_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    grounding_markdown_path = tmp_path / "grounding" / "summary.md"
    grounding_markdown_path.write_text("# grounding\n", encoding="utf-8")

    grounding_calls = {"count": 0}

    def fake_grounding(*, instruction, target_name, max_steps, confidence_threshold, grounding_log_dir=None, **kwargs):
        del instruction, target_name, max_steps, confidence_threshold, grounding_log_dir, kwargs
        grounding_calls["count"] += 1
        return grounding_summary, grounding_summary_path, grounding_markdown_path

    class FailExecutor:
        def __init__(self, *args, **kwargs):
            raise AssertionError("Robot executor should not be created during dry-run")

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "run_so101_vlm_grounded_dry_run", fake_grounding)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "LeRobotSOARMExecutor", FailExecutor)

    summary, summary_path, markdown_path = run_so101_vlm_primitive_reach_module.run_so101_vlm_primitive_reach(
        instruction="penを取って",
        target_name="pen",
        max_steps=5,
        confidence_threshold=0.6,
        primitive_preset_path=Path("configs/so101_lab/vlm_primitive/primitive_motor_presets.json"),
        dry_run=True,
        i_understand_this_will_move_robot=False,
        log_dir=tmp_path / "primitive_reach",
    )

    assert grounding_calls["count"] == 1
    assert summary_path.exists()
    assert markdown_path.exists()
    assert summary["dry_run"] is True
    assert summary["live_confirmed"] is False
    assert summary["target_reached_candidate"] is False
    assert summary["steps_executed"] == 0
    assert summary["preset_enabled"] is False
    run_dir = Path(summary["run_dir"])
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["primitive_preset"]["version"] == "v1_human_motor_delta"
    assert metadata["primitive_preset"]["presets"]["move_left_small"]["enabled"] is False
    assert metadata["steps"][0]["preset_enabled"] is False
    assert metadata["steps"][0]["execution"]["status"] == "preset_disabled"
    assert metadata["steps"][0]["execution"]["executed"] is False

    def fake_grounding_missing(*args, **kwargs):
        del args, kwargs
        return {
            **grounding_summary,
            "primitive_sequence": ["move_forward_small"],
            "final_selected_primitive": "move_forward_small",
            "target_reached_candidate": False,
        }, grounding_summary_path, grounding_markdown_path

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "run_so101_vlm_grounded_dry_run", fake_grounding_missing)
    missing_preset_path = tmp_path / "missing_preset.json"
    missing_payload = json.loads(Path("configs/so101_lab/vlm_primitive/primitive_motor_presets.json").read_text(encoding="utf-8"))
    del missing_payload["presets"]["move_forward_small"]
    missing_preset_path.write_text(json.dumps(missing_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    summary_missing, _, _ = run_so101_vlm_primitive_reach_module.run_so101_vlm_primitive_reach(
        instruction="penを取って",
        target_name="pen",
        max_steps=5,
        confidence_threshold=0.6,
        primitive_preset_path=missing_preset_path,
        dry_run=True,
        i_understand_this_will_move_robot=False,
        log_dir=tmp_path / "primitive_reach_missing",
    )
    metadata_missing = json.loads((Path(summary_missing["run_dir"]) / "metadata.json").read_text(encoding="utf-8"))
    assert metadata_missing["steps"][0]["execution"]["status"] == "preset_missing"

    enabled_preset_path = tmp_path / "enabled_presets.json"
    enabled_payload = json.loads(Path("configs/so101_lab/vlm_primitive/primitive_motor_presets.json").read_text(encoding="utf-8"))
    enabled_payload["presets"]["move_left_small"]["enabled"] = True
    enabled_preset_path.write_text(json.dumps(enabled_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    class DryRunFailExecutor:
        def __init__(self, *args, **kwargs):
            raise AssertionError("Robot executor should not be created during dry-run even when preset is enabled")

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "run_so101_vlm_grounded_dry_run", fake_grounding)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "LeRobotSOARMExecutor", DryRunFailExecutor)
    summary_dry_enabled, _, _ = run_so101_vlm_primitive_reach_module.run_so101_vlm_primitive_reach(
        instruction="penを取って",
        target_name="pen",
        max_steps=5,
        confidence_threshold=0.6,
        primitive_preset_path=enabled_preset_path,
        dry_run=True,
        i_understand_this_will_move_robot=False,
        log_dir=tmp_path / "primitive_reach_dry_enabled",
    )
    metadata_dry_enabled = json.loads((Path(summary_dry_enabled["run_dir"]) / "metadata.json").read_text(encoding="utf-8"))
    assert metadata_dry_enabled["steps"][0]["execution"]["status"] == "dry_run_not_executed"

    class FakeRobot:
        def __init__(self):
            self.is_connected = False
            self.state = {
                "shoulder_pan.pos": 0.0,
                "shoulder_lift.pos": 0.0,
                "elbow_flex.pos": 0.0,
                "wrist_flex.pos": 0.0,
                "wrist_roll.pos": 0.0,
                "gripper.pos": 32.0,
            }
            self.sent_actions = []

        def connect(self, calibrate=False):
            del calibrate
            self.is_connected = True

        def disconnect(self):
            self.is_connected = False

        def get_observation(self):
            return dict(self.state)

        def send_action(self, action):
            self.sent_actions.append(dict(action))
            self.state.update(action)
            return dict(self.state)

    class FakeExecutor:
        def __init__(self, *args, **kwargs):
            del args, kwargs
            self.robot = FakeRobot()

        def ensure_connected(self):
            self.robot.connect()
            return self.robot

        def disconnect(self):
            self.robot.disconnect()

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "LeRobotSOARMExecutor", FakeExecutor)
    monkeypatch.setattr(so101_vlm_primitive_motion_module.time, "sleep", lambda *_args, **_kwargs: None)
    summary_live, _, _ = run_so101_vlm_primitive_reach_module.run_so101_vlm_primitive_reach(
        instruction="penを取って",
        target_name="pen",
        max_steps=5,
        confidence_threshold=0.6,
        primitive_preset_path=enabled_preset_path,
        dry_run=False,
        i_understand_this_will_move_robot=True,
        log_dir=tmp_path / "primitive_reach_live",
    )
    run_dir_live = Path(summary_live["run_dir"])
    metadata_live = json.loads((run_dir_live / "metadata.json").read_text(encoding="utf-8"))
    assert summary_live["steps_executed"] == 1
    assert summary_live["live_confirmed"] is True
    assert metadata_live["steps"][0]["preset_enabled"] is True
    assert metadata_live["steps"][0]["execution"]["executed"] is True
    assert metadata_live["steps"][0]["execution"]["status"] == "ok"
    assert metadata_live["steps"][0]["execution"]["command_sequence"]
    assert metadata_live["steps"][0]["motion_observation"]["state_delta_l2"] is not None

    def fail_if_called(*args, **kwargs):
        del args, kwargs
        raise AssertionError("VLM grounding should not be called in calibration mode")

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "run_so101_vlm_grounded_dry_run", fail_if_called)
    summary_calibration, _, _ = run_so101_vlm_primitive_reach_module.run_so101_vlm_primitive_reach(
        instruction="penを取って",
        target_name="pen",
        max_steps=5,
        confidence_threshold=0.6,
        primitive_preset_path=enabled_preset_path,
        calibration_mode=True,
        force_primitive="move_left_small",
        dry_run=True,
        i_understand_this_will_move_robot=False,
        log_dir=tmp_path / "primitive_reach_calibration",
    )
    assert summary_calibration["calibration_mode"] is True
    assert summary_calibration["max_steps"] == 1
    metadata_calibration = json.loads((Path(summary_calibration["run_dir"]) / "metadata.json").read_text(encoding="utf-8"))
    assert metadata_calibration["steps"][0]["forced_primitive"] == "move_left_small"

    with pytest.raises(ValueError, match="required when --calibration-mode=true"):
        run_so101_vlm_primitive_reach_module.run_so101_vlm_primitive_reach(
            instruction="penを取って",
            target_name="pen",
            max_steps=5,
            confidence_threshold=0.6,
            primitive_preset_path=enabled_preset_path,
            calibration_mode=True,
            force_primitive=None,
            dry_run=True,
            i_understand_this_will_move_robot=False,
            log_dir=tmp_path / "primitive_reach_calibration_error",
        )


def test_phase24_vlm_primitive_reach_pre_primitive_runs_before_grounding(tmp_path, monkeypatch):
    catalog_payload = json.loads(Path("configs/so101_lab/vlm_primitive/primitive_motor_presets.json").read_text(encoding="utf-8"))
    catalog_payload["presets"]["move_forward_small"]["enabled"] = True
    catalog_payload["presets"]["reach_start_pose"] = {
        "enabled": True,
        "source": "leader_recorded",
        "execution_mode": "absolute_pose",
        "record_mode": "start_end_pose",
        "absolute_pose_source": "leader",
        "record_seconds": 0.2,
        "sample_hz": 5.0,
        "repeat": 1,
        "settle_s": 0.0,
        "start_state": {
            "shoulder_pan": 100.0,
            "shoulder_lift": 90.0,
            "elbow_flex": 80.0,
            "wrist_flex": 70.0,
            "wrist_roll": 60.0,
            "gripper": 30.0,
        },
        "end_state": {
            "shoulder_pan": 111.0,
            "shoulder_lift": 99.0,
            "elbow_flex": 50.0,
            "wrist_flex": 77.0,
            "wrist_roll": 66.0,
            "gripper": 35.0,
        },
        "target_state": {
            "shoulder_pan": 111.0,
            "shoulder_lift": 99.0,
            "elbow_flex": 50.0,
            "wrist_flex": 77.0,
            "wrist_roll": 66.0,
            "gripper": 35.0,
        },
        "leader_start_state": {
            "shoulder_pan": 100.0,
            "shoulder_lift": 90.0,
            "elbow_flex": 80.0,
            "wrist_flex": 70.0,
            "wrist_roll": 60.0,
            "gripper": 30.0,
        },
        "leader_end_state": {
            "shoulder_pan": 111.0,
            "shoulder_lift": 99.0,
            "elbow_flex": 50.0,
            "wrist_flex": 77.0,
            "wrist_roll": 66.0,
            "gripper": 35.0,
        },
        "follower_start_state": {
            "shoulder_pan": 100.0,
            "shoulder_lift": 90.0,
            "elbow_flex": 80.0,
            "wrist_flex": 70.0,
            "wrist_roll": 60.0,
            "gripper": 30.0,
        },
        "follower_end_state": {
            "shoulder_pan": 111.0,
            "shoulder_lift": 99.0,
            "elbow_flex": 50.0,
            "wrist_flex": 77.0,
            "wrist_roll": 66.0,
            "gripper": 35.0,
        },
        "deltas": [],
        "human_note": "pre primitive init pose",
        "recorded_at": "2026-06-24T00:00:00",
        "sample_count": 2,
    }
    catalog_path = tmp_path / "vlm_primitive_catalog.json"
    catalog_path.write_text(json.dumps(catalog_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    call_order: list[str] = []
    captured_robot: dict[str, Any] = {}

    class FakeRobot:
        def __init__(self):
            self.is_connected = False
            self.state = {
                "shoulder_pan.pos": 0.0,
                "shoulder_lift.pos": 0.0,
                "elbow_flex.pos": 0.0,
                "wrist_flex.pos": 0.0,
                "wrist_roll.pos": 0.0,
                "gripper.pos": 0.0,
            }

        def connect(self, calibrate=False):
            del calibrate
            self.is_connected = True

        def disconnect(self):
            self.is_connected = False

        def get_observation(self):
            return dict(self.state)

        def send_action(self, action):
            call_order.append("send_action")
            self.state.update(action)
            return dict(self.state)

    class FakeExecutor:
        def __init__(self, *args, **kwargs):
            del args, kwargs
            self.robot = FakeRobot()

        def ensure_connected(self):
            self.robot.connect()
            captured_robot["robot"] = self.robot
            return self.robot

        def disconnect(self):
            self.robot.disconnect()

    grounding_payload = {
        "phase": "grounded_dry_run",
        "instruction": "penを取って",
        "requested_target_name": "pen",
        "raw_target_name": "pen",
        "normalized_target_name": "pen",
        "target_name_match": True,
        "instruction_target_match": True,
        "instruction_target_expected": "pen",
        "target_visible": True,
        "confidence": 0.82,
        "target_location": "front center",
        "target_grid": {"x": 0.0, "y": 1.0, "x_label": "center", "y_label": "front"},
        "max_steps": 5,
        "confidence_threshold": 0.6,
        "steps_evaluated": 1,
        "final_selected_primitive": "move_forward_small",
        "primitive_sequence": ["move_forward_small"],
        "target_reached_candidate": False,
        "completed": True,
        "dry_run": True,
        "executed": False,
    }
    grounding_summary_path = tmp_path / "grounding" / "summary.json"
    grounding_summary_path.parent.mkdir(parents=True, exist_ok=True)
    grounding_summary_path.write_text(json.dumps(grounding_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    grounding_markdown_path = tmp_path / "grounding" / "summary.md"
    grounding_markdown_path.write_text("# grounding\n", encoding="utf-8")

    def fake_grounding(*, instruction, target_name, max_steps, confidence_threshold, grounding_log_dir=None, **kwargs):
        del instruction, target_name, max_steps, confidence_threshold, grounding_log_dir, kwargs
        call_order.append("grounding")
        robot = captured_robot["robot"]
        assert robot.state["shoulder_pan.pos"] == 111.0
        assert robot.state["wrist_flex.pos"] == 77.0
        assert robot.state["wrist_roll.pos"] == 66.0
        assert robot.state["gripper.pos"] == 35.0
        return grounding_payload, grounding_summary_path, grounding_markdown_path

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "run_so101_vlm_grounded_dry_run", fake_grounding)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "LeRobotSOARMExecutor", FakeExecutor)
    monkeypatch.setattr(so101_vlm_primitive_motion_module.time, "sleep", lambda *_args, **_kwargs: None)

    summary, _, _ = run_so101_vlm_primitive_reach_module.run_so101_vlm_primitive_reach(
        instruction="penを取って",
        target_name="pen",
        max_steps=5,
        confidence_threshold=0.6,
        primitive_source="leader_recorded",
        leader_primitive_path=catalog_path,
        pre_primitive="reach_start_pose",
        dry_run=False,
        i_understand_this_will_move_robot=True,
        absolute_pose_duration_s=0.01,
        absolute_pose_hold_s=0.0,
        relative_delta_duration_s=0.0,
        log_dir=tmp_path / "primitive_reach_pre_primitive",
    )

    metadata = json.loads((Path(summary["run_dir"]) / "metadata.json").read_text(encoding="utf-8"))
    assert summary["pre_primitive"] == "reach_start_pose"
    assert summary["pre_primitive_execution_mode"] == "absolute_pose"
    assert summary["pre_primitive_state_before"]
    assert summary["pre_primitive_state_after"]
    assert summary["pre_primitive_abs_error_after"]
    assert summary["selection_mode"] == "primitive_direct"
    assert summary["steps_executed"] == 1
    assert summary["primitive_sequence"] == ["move_forward_small"]
    assert summary["locked_motors"] == ["wrist_flex", "wrist_roll", "gripper"]
    assert summary["lock_source_primitive"] == "reach_start_pose"
    assert summary["main_primitive_execution_mode"] == "relative_delta"
    assert summary["main_primitive_action_after_lock"]["wrist_flex.pos"] == 77.0
    assert summary["main_primitive_action_after_lock"]["wrist_roll.pos"] == 66.0
    assert summary["main_primitive_action_after_lock"]["gripper.pos"] == 35.0
    assert summary["main_primitive_action_to_send"]["shoulder_lift.pos"] != 0.0
    assert "grounding" in call_order
    assert "send_action" in call_order
    assert call_order.index("grounding") > call_order.index("send_action")
    assert metadata["primitive_sequence"] == ["move_forward_small"]
    assert metadata["steps"][0]["primitive_role"] == "main_primitive"
    assert metadata["steps"][0]["pre_primitive"] == "reach_start_pose"
    assert metadata["steps"][0]["execution"]["status"] == "ok"
    assert metadata["steps"][0]["execution"]["lock_applied"] is True


def test_phase24_vlm_primitive_reach_before_pre_primitive_locks_target_before_motion(tmp_path, monkeypatch):
    catalog_payload = json.loads(
        Path("configs/so101_lab/vlm_primitive/leader_recorded_primitives.json").read_text(encoding="utf-8")
    )
    catalog_payload["presets"]["move_left_small"]["enabled"] = True
    catalog_payload["presets"]["reach_start_pose"] = {
        "enabled": True,
        "source": "leader_recorded",
        "execution_mode": "absolute_pose",
        "record_mode": "start_end_pose",
        "absolute_pose_source": "leader",
        "record_seconds": 0.2,
        "sample_hz": 5.0,
        "repeat": 1,
        "settle_s": 0.0,
        "start_state": {"shoulder_pan": 100.0},
        "end_state": {"shoulder_pan": 111.0},
        "target_state": {"shoulder_pan": 111.0},
        "leader_start_state": {"shoulder_pan": 100.0},
        "leader_end_state": {"shoulder_pan": 111.0},
        "follower_start_state": {"shoulder_pan": 100.0},
        "follower_end_state": {"shoulder_pan": 111.0},
        "deltas": [],
        "human_note": "pre primitive init pose",
        "recorded_at": "2026-06-24T00:00:00",
        "sample_count": 2,
    }
    catalog_path = tmp_path / "vlm_primitive_catalog_before_prelock.json"
    catalog_path.write_text(json.dumps(catalog_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    call_order: list[str] = []

    class FakeRobot:
        def __init__(self):
            self.is_connected = False
            self.state = {"shoulder_pan.pos": 0.0}

        def connect(self, calibrate=False):
            del calibrate
            self.is_connected = True

        def disconnect(self):
            self.is_connected = False

        def get_observation(self):
            return dict(self.state)

        def send_action(self, action):
            call_order.append("send_action")
            self.state.update(action)
            return dict(self.state)

    class FakeExecutor:
        def __init__(self, *args, **kwargs):
            del args, kwargs
            self.robot = FakeRobot()

        def ensure_connected(self):
            self.robot.connect()
            return self.robot

        def disconnect(self):
            self.robot.disconnect()

    def fake_live_grounding(*, scene_name_override=None, **kwargs):
        del kwargs
        if scene_name_override == "pre_target_lock":
            (tmp_path / "grounding").mkdir(parents=True, exist_ok=True)
            call_order.append("pre_target_lock")
            return (
                {
                    "phase": "grounding_live_scene_observer",
                    "grounding_phase": "live_camera_scene_observer",
                    "grounding_dry_run": False,
                    "instruction": "スポンジを取って",
                    "requested_target_name": "blue marked sponge",
                    "raw_target_name": "blue marked sponge",
                    "normalized_target_name": "blue_marked_sponge",
                    "target_visible": True,
                    "confidence": 0.95,
                    "confidence_threshold": 0.6,
                    "target_candidate_valid": True,
                    "pen_candidate_valid": True,
                    "selected_target_bbox_xyxy": [90, 90, 130, 130],
                    "selected_target_center_xy": [110.0, 110.0],
                    "selected_pen_bbox_xyxy": [90, 90, 130, 130],
                    "selected_pen_center_xy": [110.0, 110.0],
                    "vlm_pen_candidate_confidence": 0.92,
                    "image_width": 320,
                    "image_height": 240,
                    "camera_profile": "overhead_only_vla_receiver",
                    "geometry_camera": "top",
                    "enabled_camera_roles": ["top"],
                    "top_frame_path": str(tmp_path / "captures" / "pre_target_lock_top_original.png"),
                    "top_frame_available": True,
                    "top_frame_width": 320,
                    "top_frame_height": 240,
                    "original_image_path": str(tmp_path / "captures" / "pre_target_lock_top_original.png"),
                    "detection_debug_image_path": str(tmp_path / "captures" / "pre_target_lock_detection_debug.png"),
                    "vlm_candidate_image_path": str(tmp_path / "captures" / "pre_target_lock_candidate_image.png"),
                    "scene_observer_path": str(tmp_path / "grounding" / "pre_target_lock_scene.json"),
                    "target_profile_name": "blue_marked_sponge",
                    "selected_gripper_marker_center_xy": None,
                    "selected_gripper_marker_bbox_xyxy": None,
                    "gripper_marker_candidate_valid": False,
                },
                tmp_path / "grounding" / "pre_target_lock_summary.json",
                tmp_path / "grounding" / "pre_target_lock_summary.md",
            )
        (tmp_path / "grounding").mkdir(parents=True, exist_ok=True)
        call_order.append("step_000_grounding")
        return (
            {
                "phase": "grounding_live_scene_observer",
                "grounding_phase": "live_camera_scene_observer",
                "grounding_dry_run": False,
                "instruction": "スポンジを取って",
                "requested_target_name": "blue marked sponge",
                "raw_target_name": "unknown",
                "normalized_target_name": "unknown",
                "instruction_target_match": "ambiguous",
                "target_visible": True,
                "confidence": 0.91,
                "confidence_threshold": 0.6,
                "target_candidate_valid": False,
                "pen_candidate_valid": False,
                "selected_target_bbox_xyxy": None,
                "selected_target_center_xy": None,
                "selected_pen_bbox_xyxy": None,
                "selected_pen_center_xy": None,
                "selected_gripper_marker_center_xy": [180.0, 112.0],
                "selected_gripper_marker_bbox_xyxy": [170, 102, 190, 122],
                "gripper_marker_candidate_valid": True,
                "image_width": 320,
                "image_height": 240,
                "camera_profile": "overhead_only_vla_receiver",
                "geometry_camera": "top",
                "enabled_camera_roles": ["top"],
                "top_frame_path": str(tmp_path / "captures" / "step_000_top_original.png"),
                "top_frame_available": True,
                "top_frame_width": 320,
                "top_frame_height": 240,
                "original_image_path": str(tmp_path / "captures" / "step_000_top_original.png"),
                "detection_debug_image_path": str(tmp_path / "captures" / "step_000_detection_debug.png"),
                "vlm_candidate_image_path": str(tmp_path / "captures" / "step_000_candidate_image.png"),
                "scene_observer_path": str(tmp_path / "grounding" / "step_000_scene.json"),
                "target_profile_name": "blue_marked_sponge",
                "target_label": "blue marked sponge",
            },
            tmp_path / "grounding" / "step_000_summary.json",
            tmp_path / "grounding" / "step_000_summary.md",
        )

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "_load_live_grounding_summary", fake_live_grounding)
    monkeypatch.setattr(
        so101_vlm_primitive_motion_module,
        "_capture_multiview_frames",
        lambda **kwargs: (
            {
                "camera_profile": "overhead_only_vla_receiver",
                "geometry_camera": "top",
                "enabled_camera_roles": ["top"],
                "camera_results": {
                    "top": {
                        "role": "top",
                        "image_path": str(tmp_path / "captures" / "preflight_top.png"),
                        "metadata_path": str(tmp_path / "captures" / "preflight_top.json"),
                        "source_type": "vla_receiver",
                        "available": True,
                        "frame_width": 320,
                        "frame_height": 240,
                        "mean_brightness": 120.0,
                    }
                },
            },
            [],
        ),
    )
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "LeRobotSOARMExecutor", FakeExecutor)
    monkeypatch.setattr(so101_vlm_primitive_motion_module.time, "sleep", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "_sync_locked_target_fields_to_scene_observer", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "_annotate_selected_geometry_debug_image", lambda **_kwargs: None)

    summary, _, _ = run_so101_vlm_primitive_reach_module.run_so101_vlm_primitive_reach(
        instruction="スポンジを取って",
        target_name="blue marked sponge",
        max_steps=1,
        confidence_threshold=0.6,
        primitive_source="leader_recorded",
        leader_primitive_path=catalog_path,
        selection_mode="state_machine",
        pre_primitive="reach_start_pose",
        target_profile_name="blue_marked_sponge",
        target_lock_timing="before_pre_primitive",
        vlm_selection_frequency="init_only",
        dry_run=False,
        i_understand_this_will_move_robot=True,
        absolute_pose_duration_s=0.01,
        absolute_pose_hold_s=0.0,
        relative_delta_duration_s=0.0,
        log_dir=tmp_path / "primitive_reach_before_prelock",
    )

    assert call_order[0] == "pre_target_lock"
    assert "send_action" in call_order
    assert call_order.index("pre_target_lock") < call_order.index("send_action")
    assert summary["target_lock_timing"] == "before_pre_primitive"
    assert summary["pre_primitive_target_lock_attempted"] is True
    assert summary["pre_primitive_target_lock_success"] is True
    assert summary["pre_primitive_locked_target_bbox_xyxy"] == [90, 90, 130, 130]
    assert summary["locked_target_active"] is True
    assert summary["locked_target_source_phase"] == "before_pre_primitive"
    assert summary["geometry_uses_pre_primitive_locked_target"] is True
    assert summary["post_pre_primitive_target_visible_cv"] is False
    assert summary["pregrasp_dx_px"] == 70.0
    assert summary["selected_geometry_action"] == "move_left_tiny"
    assert summary["state_machine_selected_primitive"] == "move_left_small"
    assert summary["dx_before_action"] == 70.0
    assert summary["dy_before_action"] == 2.0
    assert summary["dx_after_action"] == 70.0
    assert summary["dy_after_action"] == 2.0
    assert summary["executed_primitive_name"] == "move_left_small"
    assert summary["horizontal_primitive_expected_image_direction"] == "image-left"
    assert summary["horizontal_error_reduced"] is False
    assert summary["execution_block_reason"] == ""
    assert summary["steps_executed"] == 1

    metadata = json.loads((Path(summary["run_dir"]) / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["steps"][0]["dx_before_action"] == 70.0
    assert metadata["steps"][0]["dx_after_action"] == 70.0
    assert metadata["steps"][0]["executed_primitive_name"] == "move_left_small"
    assert metadata["steps"][0]["horizontal_primitive_expected_image_direction"] == "image-left"


def test_phase24_state_machine_inverts_horizontal_primitives():
    selected = so101_vlm_primitive_motion_module._select_state_machine_step(
        {
            "selected_geometry_action": "move_left_tiny",
            "pregrasp_geometry_reason": "left correction",
        },
        [],
        {"presets": {"move_right_small": {"enabled": True}, "move_left_small": {"enabled": True}}},
        invert_horizontal_primitives=True,
    )

    assert selected["requested_geometry_action"] == "move_left_tiny"
    assert selected["effective_geometry_action"] == "move_right_tiny"
    assert selected["horizontal_primitives_inverted"] is True
    assert selected["selected_primitive"] == "move_right_small"


def test_phase24_vector_policy_selects_primitive_with_best_predicted_distance():
    selected = so101_vlm_primitive_motion_module._select_vector_policy_step(
        {
            "locked_target_center_xy": [80.0, 100.0],
            "selected_gripper_marker_center_xy": [100.0, 100.0],
            "target_visible": True,
        },
        {
            "presets": {
                "move_left_small": {"enabled": True},
                "move_right_small": {"enabled": True},
                "move_forward_tiny": {"enabled": True},
            }
        },
        primitive_vector_map={
            "vectors": {
                "move_left_small": {"marker_dx_px": -15.0, "marker_dy_px": 0.0},
                "move_right_small": {"marker_dx_px": 15.0, "marker_dy_px": 0.0},
                "move_forward_tiny": {"marker_dx_px": 0.0, "marker_dy_px": -10.0},
            }
        },
        min_improvement_px=5.0,
        stop_distance_px=3.0,
    )

    assert selected["selected_primitive"] == "move_left_small"
    assert selected["vector_policy_selected_primitive"] == "move_left_small"
    assert selected["vector_policy_current_error_xy"] == [-20.0, 0.0]
    assert selected["vector_policy_current_distance_px"] == 20.0
    assert selected["vector_policy_best_predicted_distance_px"] == 5.0
    assert selected["vector_policy_improvement_px"] == 15.0
    assert selected["vector_policy_target_center_xy"] == [80.0, 100.0]
    assert selected["completed"] is False


def test_phase24_vector_policy_stops_when_best_improvement_is_too_small():
    selected = so101_vlm_primitive_motion_module._select_vector_policy_step(
        {
            "locked_target_center_xy": [80.0, 100.0],
            "selected_gripper_marker_center_xy": [100.0, 100.0],
            "target_visible": True,
        },
        {
            "presets": {
                "move_left_small": {"enabled": True},
                "move_right_small": {"enabled": True},
            }
        },
        primitive_vector_map={
            "vectors": {
                "move_left_small": {"marker_dx_px": -2.0, "marker_dy_px": 0.0},
                "move_right_small": {"marker_dx_px": 2.0, "marker_dy_px": 0.0},
            }
        },
        min_improvement_px=5.0,
        stop_distance_px=3.0,
    )

    assert selected["selected_primitive"] == "stop"
    assert selected["vector_policy_stop_reason"] == "improvement_too_small"
    assert selected["completed"] is True


def test_phase24_vector_policy_uses_grasp_target_center_for_distance():
    selected = so101_vlm_primitive_motion_module._select_vector_policy_step(
        {
            "locked_target_center_xy": [80.0, 100.0],
            "grasp_target_center": [90.0, 100.0],
            "selected_gripper_marker_center_xy": [100.0, 100.0],
            "target_visible": True,
        },
        {
            "presets": {
                "move_left_small": {"enabled": True},
                "move_forward_tiny": {"enabled": True},
            }
        },
        primitive_vector_map={
            "vectors": {
                "move_left_small": {"marker_dx_px": -5.0, "marker_dy_px": 0.0},
                "move_forward_tiny": {"marker_dx_px": 0.0, "marker_dy_px": -3.0},
            }
        },
        min_improvement_px=1.0,
        stop_distance_px=3.0,
    )

    assert selected["vector_policy_target_center_xy"] == [90.0, 100.0]
    assert selected["vector_policy_current_error_xy"] == [-10.0, 0.0]
    assert selected["vector_policy_current_distance_px"] == 10.0
    assert selected["selected_primitive"] == "move_left_small"


def test_phase24_compute_grasp_target_metrics_applies_radial_correction():
    metrics = so101_vlm_primitive_motion_module._compute_grasp_target_metrics(
        target_center_xy=[500.0, 240.0],
        target_bbox_xyxy=[460, 220, 540, 260],
        locked_target_bbox_xyxy=[460, 220, 540, 260],
        marker_center_xy=[500.0, 240.0],
        image_width=640,
        image_height=480,
        target_profile={
            "image_center_px": {"x": 320, "y": 240},
            "target_bbox_shrink_for_grasp": {
                "enabled": True,
                "scale_x": 0.55,
                "scale_y": 0.55,
                "anchor": "center",
            },
            "radial_grasp_target_correction": {
                "enabled": True,
                "direction": "toward_image_center",
                "radius_points": [
                    {"radius_px": 0, "offset_px": 0},
                    {"radius_px": 160, "offset_px": 10},
                    {"radius_px": 220, "offset_px": 20},
                ],
                "max_offset_px": 35,
            },
        },
        camera_profile_payload={},
    )

    assert metrics["image_center_px"] == [320.0, 240.0]
    assert metrics["target_center"] == [500.0, 240.0]
    assert metrics["target_box"] == [460, 220, 540, 260]
    assert metrics["locked_target_box"] == [460, 220, 540, 260]
    assert metrics["grasp_target_box"] == [478, 229, 522, 251]
    assert metrics["grasp_base_center"] == pytest.approx([500.0, 240.0])
    assert metrics["target_image_radius_px"] == pytest.approx(180.0)
    assert metrics["radial_grasp_target_correction_enabled"] is True
    assert metrics["radial_grasp_target_correction_direction"] == "toward_image_center"
    assert metrics["radial_grasp_target_offset_px"] == pytest.approx(13.333333333333334)
    assert metrics["grasp_target_center"] == pytest.approx([486.6666666666667, 240.0])
    assert metrics["distance_to_target_center_px"] == pytest.approx(0.0)
    assert metrics["distance_to_grasp_target_px"] == pytest.approx(13.333333333333314)


def test_phase24_compute_grasp_target_metrics_supports_away_from_image_center():
    metrics = so101_vlm_primitive_motion_module._compute_grasp_target_metrics(
        target_center_xy=[500.0, 240.0],
        target_bbox_xyxy=[460, 220, 540, 260],
        locked_target_bbox_xyxy=[460, 220, 540, 260],
        marker_center_xy=[500.0, 240.0],
        image_width=640,
        image_height=480,
        target_profile={
            "image_center_px": {"x": 320, "y": 240},
            "target_bbox_shrink_for_grasp": {
                "enabled": True,
                "scale_x": 0.55,
                "scale_y": 0.55,
                "anchor": "center",
            },
            "radial_grasp_target_correction": {
                "enabled": True,
                "direction": "away_from_image_center",
                "radius_points": [
                    {"radius_px": 0, "offset_px": 0},
                    {"radius_px": 160, "offset_px": 10},
                    {"radius_px": 220, "offset_px": 20},
                ],
                "max_offset_px": 35,
            },
        },
        camera_profile_payload={},
    )

    assert metrics["radial_grasp_target_correction_direction"] == "away_from_image_center"
    assert metrics["grasp_base_center"] == pytest.approx([500.0, 240.0])
    assert metrics["grasp_target_center"] == pytest.approx([513.3333333333334, 240.0])


def test_phase24_vector_policy_logs_terminal_stop_step_and_holds_pose(tmp_path, monkeypatch):
    (tmp_path / "grounding").mkdir(parents=True, exist_ok=True)
    (tmp_path / "captures").mkdir(parents=True, exist_ok=True)
    catalog = {
        "version": "v1",
        "presets": {
            "reach_start_pose_pen_v1": {
                "enabled": True,
                "execution_mode": "absolute_pose",
                "target_state": {"joint1.pos": 0.0, "joint2.pos": 0.0},
                "repeat": 1,
                "settle_s": 0.0,
            },
            "move_left_small": {
                "enabled": True,
                "execution_mode": "relative_delta",
                "deltas": [{"motor": "shoulder_pan", "delta": -1.0}],
                "repeat": 1,
                "settle_s": 0.0,
            },
        },
    }
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")
    vector_map_path = tmp_path / "vectors.json"
    vector_map_path.write_text(
        json.dumps(
            {
                "version": "v1",
                "target_profile": "blue_marked_sponge",
                "camera_profile": "overhead_only_vla_receiver",
                "pre_primitive": "reach_start_pose_pen_v1",
                "vectors": {"move_left_small": {"marker_dx_px": -18.0, "marker_dy_px": 0.0}},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    class FakeExecutor:
        instances: list["FakeExecutor"] = []

        def __init__(self, **kwargs):
            del kwargs
            self.actions: list[dict[str, float]] = []
            self.connected = True
            FakeExecutor.instances.append(self)

        def ensure_connected(self):
            return self

        def get_observation(self):
            return {"joint1.pos": 1.0, "joint2.pos": 2.0}

        def send_action(self, action):
            self.actions.append(dict(action))

        def disconnect(self):
            self.connected = False

    stop_motion_calls: list[str] = []
    grounding_calls = {"step": 0}

    def fake_live_grounding(*, scene_name_override=None, step_index=0, **kwargs):
        del kwargs
        if scene_name_override == "pre_target_lock":
            return (
                {
                    "pen_candidate_valid": True,
                    "selected_pen_bbox_xyxy": [90, 90, 130, 130],
                    "selected_pen_center_xy": [110.0, 110.0],
                    "selected_target_bbox_xyxy": [90, 90, 130, 130],
                    "selected_target_center_xy": [110.0, 110.0],
                    "locked_target_bbox_xyxy": [90, 90, 130, 130],
                    "locked_target_center_xy": [110.0, 110.0],
                    "vlm_pen_candidate_confidence": 0.95,
                },
                tmp_path / "grounding" / "pre_target_lock_summary.json",
                tmp_path / "grounding" / "pre_target_lock_summary.md",
            )
        grounding_calls["step"] += 1
        if grounding_calls["step"] == 1:
            marker_center = [130.0, 110.0]
            candidate_path = tmp_path / "captures" / "step_000_candidate_image.png"
            debug_path = tmp_path / "captures" / "step_000_detection_debug.png"
            image_path = tmp_path / "captures" / "step_000_top_original.png"
        else:
            marker_center = [112.0, 110.0]
            candidate_path = tmp_path / "captures" / "step_001_candidate_image.png"
            debug_path = tmp_path / "captures" / "step_001_detection_debug.png"
            image_path = tmp_path / "captures" / "step_001_top_original.png"
        return (
            {
                "phase": "grounding_live_scene_observer",
                "grounding_phase": "live_camera_scene_observer",
                "grounding_dry_run": False,
                "instruction": "スポンジを取って",
                "requested_target_name": "blue marked sponge",
                "raw_target_name": "blue marked sponge",
                "normalized_target_name": "blue_marked_sponge",
                "instruction_target_match": "matched",
                "target_visible": True,
                "confidence": 0.9,
                "confidence_threshold": 0.6,
                "target_candidate_valid": True,
                "pen_candidate_valid": True,
                "selected_target_bbox_xyxy": [90, 90, 130, 130],
                "selected_target_center_xy": [110.0, 110.0],
                "selected_pen_bbox_xyxy": [90, 90, 130, 130],
                "selected_pen_center_xy": [110.0, 110.0],
                "selected_gripper_marker_center_xy": marker_center,
                "selected_gripper_marker_bbox_xyxy": [int(marker_center[0] - 10), 100, int(marker_center[0] + 10), 120],
                "gripper_marker_candidate_valid": True,
                "image_width": 320,
                "image_height": 240,
                "camera_profile": "overhead_only_vla_receiver",
                "geometry_camera": "top",
                "enabled_camera_roles": ["top"],
                "capture_path": str(image_path),
                "original_image_path": str(image_path),
                "detection_debug_image_path": str(debug_path),
                "vlm_candidate_image_path": str(candidate_path),
                "top_frame_path": str(image_path),
                "top_frame_available": True,
                "top_frame_width": 320,
                "top_frame_height": 240,
                "target_profile_name": "blue_marked_sponge",
                "target_label": "blue marked sponge",
                "locked_target_bbox_xyxy": [90, 90, 130, 130],
                "locked_target_center_xy": [110.0, 110.0],
                "locked_target_active": True,
                "geometry_uses_locked_target": True,
                "selected_geometry_action": "move_left_tiny" if grounding_calls["step"] == 1 else "stop",
                "geometry_action": "move_left_tiny" if grounding_calls["step"] == 1 else "stop",
                "pregrasp_dx_px": -20.0 if grounding_calls["step"] == 1 else -2.0,
                "pregrasp_dy_px": 0.0,
                "stop_reason": "within_stop_distance" if grounding_calls["step"] > 1 else "",
            },
            tmp_path / "grounding" / f"step_{step_index:03d}_summary.json",
            tmp_path / "grounding" / f"step_{step_index:03d}_summary.md",
        )

    def fake_execute(robot, primitive, preset, **kwargs):
        del preset, kwargs
        return {
            "repeat": 1,
            "settle_s": 0.0,
            "absolute_pose_duration_s": None,
            "absolute_pose_hold_s": None,
            "absolute_pose_control_hz": None,
            "absolute_pose_tolerance": None,
            "absolute_pose_send_mode": None,
            "absolute_pose_wait_until_reached": None,
            "absolute_pose_reached": None,
            "absolute_pose_reach_wait_s": None,
            "absolute_pose_reach_tolerance": None,
            "absolute_pose_max_wait_s": None,
            "absolute_pose_abs_error_after_wait": None,
            "absolute_pose_direct_sent": None,
            "absolute_pose_duration_ignored": None,
            "relative_delta_duration_s": 0.0,
            "relative_delta_control_hz": 20.0,
            "command_delta": [{"motor": "shoulder_pan", "delta": -1.0}] if primitive == "move_left_small" else [],
            "command_sequence": [{"joint1.pos": 1.0, "joint2.pos": 2.0}],
            "target_state": {"joint1.pos": 1.0, "joint2.pos": 2.0},
            "action_to_send": {"joint1.pos": 1.0, "joint2.pos": 2.0},
            "current_state_before": {"state_keys": ["joint1.pos", "joint2.pos"], "state_values": [1.0, 2.0]},
            "current_state_after": {"state_keys": ["joint1.pos", "joint2.pos"], "state_values": [1.0, 2.0]},
            "abs_error_before": {},
            "abs_error_after_move": {},
            "abs_error_after_hold": {},
            "abs_error_after": {},
            "motor_filter_applied": False,
            "send_action_count": 0,
            "move_send_action_count": 0,
            "hold_send_action_count": 0,
            "relative_delta_send_action_count": 0,
            "relative_delta_first_action_sent_at": None,
            "relative_delta_last_action_sent_at": None,
            "current_state_before_relative": {"state_keys": ["joint1.pos", "joint2.pos"], "state_values": [1.0, 2.0]},
            "current_state_after_relative": {"state_keys": ["joint1.pos", "joint2.pos"], "state_values": [1.0, 2.0]},
            "abs_error_after_relative": {},
            "action_before_lock": {"joint1.pos": 1.0, "joint2.pos": 2.0},
            "action_after_lock": {"joint1.pos": 1.0, "joint2.pos": 2.0},
            "lock_applied": False,
            "lock_skipped_reason": "",
            "first_action_sent_at": None,
            "last_action_sent_at": None,
            "observed_state_samples": 1,
            "max_abs_error_joint_before": {"joint": "", "value": None},
            "max_abs_error_joint_after": {"joint": "", "value": None},
            "per_joint_error_before": {},
            "per_joint_error_after": {},
            "motion_observation": {
                "state_before": [1.0, 2.0],
                "state_after": [1.0, 2.0],
                "state_keys": ["joint1.pos", "joint2.pos"],
                "state_delta_l2": 0.0,
                "state_delta_abs_max": 0.0,
                "motion_too_small": False,
                "motion_observable_candidate": True,
                "motion_observable_note": "",
            },
            "execution_mode": "absolute_pose" if primitive == "reach_start_pose_pen_v1" else "relative_delta",
        }

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "_load_live_grounding_summary", fake_live_grounding)
    monkeypatch.setattr(
        so101_vlm_primitive_motion_module,
        "_capture_multiview_frames",
        lambda **kwargs: (
            {
                "camera_profile": "overhead_only_vla_receiver",
                "geometry_camera": "top",
                "enabled_camera_roles": ["top"],
                "camera_results": {
                    "top": {
                        "role": "top",
                        "image_path": str(tmp_path / "captures" / "preflight_top.png"),
                        "metadata_path": str(tmp_path / "captures" / "preflight_top.json"),
                        "source_type": "vla_receiver",
                        "available": True,
                        "frame_width": 320,
                        "frame_height": 240,
                        "mean_brightness": 120.0,
                    }
                },
            },
            [],
        ),
    )
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "LeRobotSOARMExecutor", FakeExecutor)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "execute_primitive_preset_motion", fake_execute)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "_sync_locked_target_fields_to_scene_observer", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "_annotate_selected_geometry_debug_image", lambda **_kwargs: None)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "stop_motion", lambda robot: stop_motion_calls.append("called"))
    monkeypatch.setattr(so101_vlm_primitive_motion_module.time, "sleep", lambda *_args, **_kwargs: None)

    summary, _, _ = run_so101_vlm_primitive_reach_module.run_so101_vlm_primitive_reach(
        instruction="スポンジを取って",
        target_name="blue marked sponge",
        max_steps=1,
        confidence_threshold=0.6,
        primitive_source="leader_recorded",
        leader_primitive_path=catalog_path,
        selection_mode="vector_policy",
        pre_primitive="reach_start_pose_pen_v1",
        target_profile_name="blue_marked_sponge",
        target_lock_timing="before_pre_primitive",
        primitive_vector_map_path=vector_map_path,
        vector_policy_min_improvement_px=5.0,
        vector_policy_stop_distance_px=5.0,
        dry_run=False,
        hold_after_stop=True,
        stop_hold_s=0.0,
        i_understand_this_will_move_robot=True,
        absolute_pose_duration_s=0.01,
        absolute_pose_hold_s=0.0,
        relative_delta_duration_s=0.0,
        log_dir=tmp_path / "vector_policy_stop_hold",
    )

    steps = [json.loads(line) for line in Path(summary["steps_path"]).read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(steps) == 2
    assert steps[-1]["step"] == 1
    assert steps[-1]["selected_primitive"] == "stop"
    assert steps[-1]["vector_policy_selected_primitive"] == "stop"
    assert steps[-1]["vector_policy_stop_reason"] == "within_stop_distance"
    assert steps[-1]["execution"]["executed"] is False
    assert steps[-1]["execution"]["status"] == "stopped"
    assert steps[-1]["capture_path"].endswith("step_001_top_original.png")
    assert steps[-1]["detection_debug_image_path"].endswith("step_001_detection_debug.png")
    assert steps[-1]["ready_for_grasp"] is True
    assert summary["target_reached_candidate"] is True
    assert summary["final_step_index"] == 1
    assert summary["final_distance_px"] == 2.0
    assert summary["final_stop_reason"] == "within_stop_distance"
    assert summary["final_hold_after_stop"] is True
    assert summary["final_hold_s"] == 0.0
    assert summary["final_hold_state"] == {"state_keys": ["joint1.pos", "joint2.pos"], "state_values": [1.0, 2.0]}
    assert summary["final_marker_center_xy"] == [112.0, 110.0]
    assert summary["final_locked_target_center_xy"] == [110.0, 110.0]
    assert summary["ready_for_grasp"] is True
    assert not stop_motion_calls
    assert FakeExecutor.instances[0].actions == [{"joint1.pos": 1.0, "joint2.pos": 2.0}]


def test_phase24_post_stop_grasp_sequence_runs_only_after_ready_for_grasp(tmp_path, monkeypatch):
    (tmp_path / "grounding").mkdir(parents=True, exist_ok=True)
    (tmp_path / "captures").mkdir(parents=True, exist_ok=True)
    catalog_payload = json.loads(Path("configs/so101_lab/vlm_primitive/leader_recorded_primitives.json").read_text(encoding="utf-8"))
    for primitive_name, delta in {
        "reach_start_pose_pen_v1": [],
        "open_gripper": [{"motor": "gripper", "delta": 2.0}],
        "wrist_down_small": [{"motor": "wrist_flex", "delta": -8.0}],
        "close_gripper": [{"motor": "gripper", "delta": -6.0}],
        "move_left_small": [{"motor": "shoulder_pan", "delta": -1.0}],
    }.items():
        entry = catalog_payload["presets"].get(primitive_name, {})
        entry.update(
            {
                "enabled": True,
                "source": "leader_recorded",
                "execution_mode": "absolute_pose" if primitive_name == "reach_start_pose_pen_v1" else "relative_delta",
                "record_mode": "start_end_pose" if primitive_name == "reach_start_pose_pen_v1" else "start_end_delta",
                "record_seconds": 0.2,
                "sample_hz": 5.0,
                "repeat": 1,
                "settle_s": 0.0,
                "deltas": delta,
                "target_state": {"joint1.pos": 0.0} if primitive_name == "reach_start_pose_pen_v1" else entry.get("target_state"),
                "human_note": primitive_name,
                "recorded_at": "2026-06-24T00:00:00",
                "sample_count": 2,
            }
        )
        catalog_payload["presets"][primitive_name] = entry
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps(catalog_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    vector_map_path = tmp_path / "vectors.json"
    vector_map_path.write_text(
        json.dumps(
            {
                "version": "v1",
                "target_profile": "blue_marked_sponge",
                "camera_profile": "overhead_only_vla_receiver",
                "pre_primitive": "reach_start_pose_pen_v1",
                "vectors": {"move_left_small": {"marker_dx_px": -18.0, "marker_dy_px": 0.0}},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    class FakeExecutor:
        def ensure_connected(self):
            return self

        def get_observation(self):
            return {"joint1.pos": 1.0, "joint2.pos": 2.0}

        def send_action(self, action):
            del action

        def disconnect(self):
            return None

    grounding_calls = {"step": 0}
    executed_primitives: list[str] = []

    def fake_live_grounding(*, scene_name_override=None, step_index=0, **kwargs):
        del kwargs, step_index
        if scene_name_override == "pre_target_lock":
            return (
                {
                    "pen_candidate_valid": True,
                    "selected_pen_bbox_xyxy": [90, 90, 130, 130],
                    "selected_pen_center_xy": [110.0, 110.0],
                    "locked_target_bbox_xyxy": [90, 90, 130, 130],
                    "locked_target_center_xy": [110.0, 110.0],
                    "vlm_pen_candidate_confidence": 0.95,
                },
                tmp_path / "grounding" / "pre_target_lock_summary.json",
                tmp_path / "grounding" / "pre_target_lock_summary.md",
            )
        grounding_calls["step"] += 1
        marker_center = [130.0, 110.0] if grounding_calls["step"] == 1 else [112.0, 110.0]
        step_name = f"step_{grounding_calls['step'] - 1:03d}"
        return (
            {
                "phase": "grounding_live_scene_observer",
                "grounding_phase": "live_camera_scene_observer",
                "grounding_dry_run": False,
                "instruction": "スポンジを取って",
                "requested_target_name": "blue marked sponge",
                "raw_target_name": "blue marked sponge",
                "normalized_target_name": "blue_marked_sponge",
                "instruction_target_match": "matched",
                "target_visible": True,
                "confidence": 0.9,
                "confidence_threshold": 0.6,
                "target_candidate_valid": True,
                "pen_candidate_valid": True,
                "selected_target_bbox_xyxy": [90, 90, 130, 130],
                "selected_target_center_xy": [110.0, 110.0],
                "selected_pen_bbox_xyxy": [90, 90, 130, 130],
                "selected_pen_center_xy": [110.0, 110.0],
                "selected_gripper_marker_center_xy": marker_center,
                "selected_gripper_marker_bbox_xyxy": [int(marker_center[0] - 10), 100, int(marker_center[0] + 10), 120],
                "gripper_marker_candidate_valid": True,
                "image_width": 320,
                "image_height": 240,
                "camera_profile": "overhead_only_vla_receiver",
                "geometry_camera": "top",
                "enabled_camera_roles": ["top"],
                "capture_path": str(tmp_path / "captures" / f"{step_name}_top_original.png"),
                "original_image_path": str(tmp_path / "captures" / f"{step_name}_top_original.png"),
                "detection_debug_image_path": str(tmp_path / "captures" / f"{step_name}_detection_debug.png"),
                "vlm_candidate_image_path": str(tmp_path / "captures" / f"{step_name}_candidate_image.png"),
                "top_frame_path": str(tmp_path / "captures" / f"{step_name}_top_original.png"),
                "top_frame_available": True,
                "top_frame_width": 320,
                "top_frame_height": 240,
                "target_profile_name": "blue_marked_sponge",
                "target_label": "blue marked sponge",
                "locked_target_bbox_xyxy": [90, 90, 130, 130],
                "locked_target_center_xy": [110.0, 110.0],
                "locked_target_active": True,
                "geometry_uses_locked_target": True,
                "selected_geometry_action": "move_left_tiny" if grounding_calls["step"] == 1 else "stop",
                "geometry_action": "move_left_tiny" if grounding_calls["step"] == 1 else "stop",
                "pregrasp_dx_px": -20.0 if grounding_calls["step"] == 1 else -2.0,
                "pregrasp_dy_px": 0.0,
                "stop_reason": "within_stop_distance" if grounding_calls["step"] > 1 else "",
            },
            tmp_path / "grounding" / f"{step_name}_summary.json",
            tmp_path / "grounding" / f"{step_name}_summary.md",
        )

    def fake_execute(robot, primitive, preset, **kwargs):
        del robot, preset, kwargs
        executed_primitives.append(primitive)
        return {
            "repeat": 1,
            "settle_s": 0.0,
            "relative_delta_duration_s": 0.0,
            "relative_delta_control_hz": 20.0,
            "command_delta": [],
            "command_sequence": [{"joint1.pos": 1.0, "joint2.pos": 2.0}],
            "target_state": {"joint1.pos": 1.0, "joint2.pos": 2.0},
            "action_to_send": {"joint1.pos": 1.0, "joint2.pos": 2.0},
            "current_state_before": {"state_keys": ["joint1.pos", "joint2.pos"], "state_values": [1.0, 2.0]},
            "current_state_after": {"state_keys": ["joint1.pos", "joint2.pos"], "state_values": [1.0, 2.0]},
            "abs_error_before": {},
            "abs_error_after_move": {},
            "abs_error_after_hold": {},
            "abs_error_after": {},
            "motor_filter_applied": False,
            "send_action_count": 1,
            "move_send_action_count": 0,
            "hold_send_action_count": 0,
            "relative_delta_send_action_count": 1,
            "relative_delta_first_action_sent_at": None,
            "relative_delta_last_action_sent_at": None,
            "current_state_before_relative": {"state_keys": ["joint1.pos", "joint2.pos"], "state_values": [1.0, 2.0]},
            "current_state_after_relative": {"state_keys": ["joint1.pos", "joint2.pos"], "state_values": [1.0, 2.0]},
            "abs_error_after_relative": {},
            "action_before_lock": {"joint1.pos": 1.0, "joint2.pos": 2.0},
            "action_after_lock": {"joint1.pos": 1.0, "joint2.pos": 2.0},
            "lock_applied": False,
            "lock_skipped_reason": "",
            "first_action_sent_at": None,
            "last_action_sent_at": None,
            "observed_state_samples": 1,
            "max_abs_error_joint_before": {"joint": "", "value": None},
            "max_abs_error_joint_after": {"joint": "", "value": None},
            "per_joint_error_before": {},
            "per_joint_error_after": {},
            "motion_observation": {
                "state_before": [1.0, 2.0],
                "state_after": [1.0, 2.0],
                "state_keys": ["joint1.pos", "joint2.pos"],
                "state_delta_l2": 0.0,
                "state_delta_abs_max": 0.0,
                "motion_too_small": False,
                "motion_observable_candidate": True,
                "motion_observable_note": "",
            },
            "execution_mode": "relative_delta",
        }

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "_load_live_grounding_summary", fake_live_grounding)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "_capture_multiview_frames", lambda **kwargs: ({"camera_profile": "overhead_only_vla_receiver", "geometry_camera": "top", "enabled_camera_roles": ["top"], "camera_results": {}}, []))
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "LeRobotSOARMExecutor", lambda **kwargs: FakeExecutor())
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "execute_primitive_preset_motion", fake_execute)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "_sync_locked_target_fields_to_scene_observer", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "_annotate_selected_geometry_debug_image", lambda **_kwargs: None)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "stop_motion", lambda robot: None)
    monkeypatch.setattr(so101_vlm_primitive_motion_module.time, "sleep", lambda *_args, **_kwargs: None)

    summary, _, _ = run_so101_vlm_primitive_reach_module.run_so101_vlm_primitive_reach(
        instruction="スポンジを取って",
        target_name="blue marked sponge",
        max_steps=1,
        confidence_threshold=0.6,
        primitive_source="leader_recorded",
        leader_primitive_path=catalog_path,
        selection_mode="vector_policy",
        pre_primitive="reach_start_pose_pen_v1",
        target_profile_name="blue_marked_sponge",
        target_lock_timing="before_pre_primitive",
        primitive_vector_map_path=vector_map_path,
        vector_policy_min_improvement_px=5.0,
        vector_policy_stop_distance_px=5.0,
        dry_run=False,
        hold_after_stop=True,
        post_stop_grasp_sequence=True,
        post_stop_grasp_primitives="open_gripper,wrist_down_small,close_gripper",
        stop_hold_s=0.0,
        i_understand_this_will_move_robot=True,
        absolute_pose_duration_s=0.01,
        absolute_pose_hold_s=0.0,
        relative_delta_duration_s=0.0,
        log_dir=tmp_path / "post_stop_grasp_sequence",
    )

    assert summary["ready_for_grasp"] is True
    assert summary["post_stop_grasp_sequence_enabled"] is True
    assert summary["post_stop_grasp_primitives"] == ["open_gripper", "wrist_down_small", "close_gripper"]
    assert summary["post_stop_grasp_executed"] is True
    assert [item["primitive"] for item in summary["post_stop_grasp_results"]] == [
        "open_gripper",
        "wrist_down_small",
        "close_gripper",
    ]
    assert all(item["executed"] for item in summary["post_stop_grasp_results"])
    assert summary["final_state_after_grasp_sequence"] == {"state_keys": ["joint1.pos", "joint2.pos"], "state_values": [1.0, 2.0]}
    assert executed_primitives[-3:] == ["open_gripper", "wrist_down_small", "close_gripper"]


def test_phase24_side_gap_post_stop_grasp_sequence_lowers_then_closes(tmp_path, monkeypatch):
    executed: list[str] = []
    observations = iter(
        [
                {
                    "available": True,
                    "image_path": str(tmp_path / "captures" / "side_gap_step_00_side_original.png"),
                    "debug_image_path": str(tmp_path / "captures" / "side_gap_step_00_side_gap_debug.png"),
                    "vertical_gap_px": 40.0,
                    "side_vertical_gap_px": 40.0,
                    "side_horizontal_gap_px": 0.0,
                    "side_grasp_x_range": [80.0, 240.0],
                    "side_horizontal_aligned": True,
                    "side_gap_horizontal_margin_px": 40.0,
                    "side_target_detection": "blue_sponge_marker",
                    "side_target_box": [120, 150, 200, 205],
                    "side_target_center": [160.0, 177.5],
                    "side_target_top": 180.0,
                    "side_target_bottom": 205.0,
                    "target_top_y": 180.0,
                    "gripper_tip_x": 150.0,
                    "gripper_tip_y": 140.0,
                    "side_gripper_tip_center": [150.0, 140.0],
                    "side_gripper_tip_box": [142, 132, 158, 148],
                    "detection_confidence": 1.0,
                },
                {
                    "available": True,
                    "image_path": str(tmp_path / "captures" / "side_gap_step_01_side_original.png"),
                    "debug_image_path": str(tmp_path / "captures" / "side_gap_step_01_side_gap_debug.png"),
                    "vertical_gap_px": 12.0,
                    "side_vertical_gap_px": 12.0,
                    "side_horizontal_gap_px": 0.0,
                    "side_grasp_x_range": [80.0, 240.0],
                    "side_horizontal_aligned": True,
                    "side_gap_horizontal_margin_px": 40.0,
                    "side_target_detection": "blue_sponge_marker",
                    "side_target_box": [120, 150, 200, 205],
                    "side_target_center": [160.0, 177.5],
                    "side_target_top": 180.0,
                    "side_target_bottom": 205.0,
                    "target_top_y": 180.0,
                    "gripper_tip_x": 151.0,
                    "gripper_tip_y": 168.0,
                    "side_gripper_tip_center": [151.0, 168.0],
                    "side_gripper_tip_box": [143, 160, 159, 176],
                    "detection_confidence": 1.0,
                },
        ]
    )

    def fake_capture(**kwargs):
        del kwargs
        return next(observations)

    def fake_execute(*, primitive, **kwargs):
        del kwargs
        executed.append(primitive)
        return {
            "primitive": primitive,
            "executed": True,
            "status": "ok",
            "state_before": {"state_keys": ["joint1.pos"], "state_values": [1.0]},
            "state_after": {"state_keys": ["joint1.pos"], "state_values": [2.0]},
            "execution_mode": "relative_delta",
            "motion_observation": {},
            "error": "",
            "primitive_source": "leader_recorded",
            "send_action_count": 1,
        }

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "_capture_side_gap_observation", fake_capture)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "_execute_post_stop_grasp_primitive", fake_execute)

    result = so101_vlm_primitive_motion_module._run_side_gap_post_stop_grasp_sequence(
        robot=object(),
        instruction="スポンジを取って",
        capture_dir=tmp_path / "captures",
        camera_role="overhead",
        camera_config=None,
        camera_index=None,
        camera_profile="overhead_only_vla_receiver",
        camera_profiles_path="configs/so101_lab/vlm_primitive/camera_profiles.json",
        geometry_camera="top",
        side_gap_camera_role="side",
        lower_primitives=["grasp_lower_stage1_v1", "grasp_lower_stage2_v1", "grasp_lower_stage3_v1"],
        target_gap_px=15.0,
        max_lower_steps=3,
        min_detection_confidence=0.5,
        debug=True,
        close_on_success=True,
        target_profile={"profile_name": "blue_marked_sponge"},
        preset_payload={"presets": {}},
        primitive_source="leader_recorded",
        absolute_pose_duration_s=0.01,
        absolute_pose_hold_s=0.0,
        absolute_pose_control_hz=20.0,
        absolute_pose_tolerance=None,
        absolute_pose_send_mode="interpolate",
        absolute_pose_wait_until_reached=False,
        absolute_pose_reach_tolerance=3.0,
        absolute_pose_max_wait_s=2.0,
        relative_delta_duration_s=0.0,
        relative_delta_control_hz=20.0,
    )

    assert executed == ["grasp_open_v1", "grasp_lower_stage1_v1"]
    assert result["side_gap_policy_enabled"] is True
    assert result["side_gap_before_px"] == 40.0
    assert result["side_gap_after_px"] == 12.0
    assert result["side_gap_stop_reason"] == "ready_but_close_disabled"
    assert result["side_gap_close_executed"] is False
    assert result["side_gap_close_on_success"] is True
    assert result["side_gap_selected_lower_primitive"] == "grasp_lower_stage1_v1"
    assert len(result["side_gap_steps"]) == 2


def test_phase24_side_gap_post_stop_grasp_sequence_can_stop_without_close(tmp_path, monkeypatch):
    executed: list[str] = []
    observations = iter(
        [
                {
                    "available": True,
                    "image_path": str(tmp_path / "captures" / "side_gap_step_00_side_original.png"),
                    "debug_image_path": "",
                    "vertical_gap_px": 10.0,
                    "side_vertical_gap_px": 10.0,
                    "side_horizontal_gap_px": 0.0,
                    "side_grasp_x_range": [80.0, 240.0],
                    "side_horizontal_aligned": True,
                    "side_gap_horizontal_margin_px": 40.0,
                    "side_target_detection": "blue_sponge_marker",
                    "side_target_box": [120, 150, 200, 205],
                    "side_target_center": [160.0, 177.5],
                    "side_target_top": 180.0,
                    "side_target_bottom": 205.0,
                    "target_top_y": 180.0,
                    "gripper_tip_x": 150.0,
                    "gripper_tip_y": 170.0,
                    "side_gripper_tip_center": [150.0, 170.0],
                    "side_gripper_tip_box": [142, 162, 158, 178],
                    "detection_confidence": 1.0,
                }
        ]
    )

    def fake_capture(**kwargs):
        del kwargs
        return next(observations)

    def fake_execute(*, primitive, **kwargs):
        del kwargs
        executed.append(primitive)
        return {
            "primitive": primitive,
            "executed": True,
            "status": "ok",
            "state_before": None,
            "state_after": None,
            "execution_mode": "relative_delta",
            "motion_observation": {},
            "error": "",
            "primitive_source": "leader_recorded",
            "send_action_count": 1,
        }

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "_capture_side_gap_observation", fake_capture)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "_execute_post_stop_grasp_primitive", fake_execute)

    result = so101_vlm_primitive_motion_module._run_side_gap_post_stop_grasp_sequence(
        robot=object(),
        instruction="スポンジを取って",
        capture_dir=tmp_path / "captures",
        camera_role="overhead",
        camera_config=None,
        camera_index=None,
        camera_profile="overhead_only_vla_receiver",
        camera_profiles_path="configs/so101_lab/vlm_primitive/camera_profiles.json",
        geometry_camera="top",
        side_gap_camera_role="side",
        lower_primitives=["grasp_lower_stage1_v1"],
        target_gap_px=15.0,
        max_lower_steps=3,
        min_detection_confidence=0.5,
        debug=False,
        close_on_success=False,
        target_profile={"profile_name": "blue_marked_sponge"},
        preset_payload={"presets": {}},
        primitive_source="leader_recorded",
        absolute_pose_duration_s=0.01,
        absolute_pose_hold_s=0.0,
        absolute_pose_control_hz=20.0,
        absolute_pose_tolerance=None,
        absolute_pose_send_mode="interpolate",
        absolute_pose_wait_until_reached=False,
        absolute_pose_reach_tolerance=3.0,
        absolute_pose_max_wait_s=2.0,
        relative_delta_duration_s=0.0,
        relative_delta_control_hz=20.0,
    )

    assert executed == ["grasp_open_v1"]
    assert result["side_gap_stop_reason"] == "ready_but_close_disabled"
    assert result["side_gap_close_executed"] is False
    assert result["side_gap_close_on_success"] is False
    assert [item["primitive"] for item in result["post_stop_grasp_results"]] == ["grasp_open_v1"]


def test_phase24_estimate_side_gap_from_image_prefers_red_marker_near_target(tmp_path):
    image_path = tmp_path / "side_gap_red_marker.png"
    image = Image.new("RGB", (320, 240), color=(235, 235, 235))
    draw = ImageDraw.Draw(image)
    draw.rectangle((120, 150, 200, 205), fill=(245, 245, 245))
    draw.rectangle((145, 160, 175, 192), fill=(40, 90, 220))
    draw.rectangle((148, 118, 164, 134), fill=(220, 20, 20))
    draw.rectangle((250, 192, 270, 212), fill=(220, 20, 20))
    image.save(image_path)

    result = so101_vlm_primitive_motion_module._estimate_side_gap_from_image(
        image_path,
        target_profile=so101_vlm_primitive_motion_module._resolve_target_profile("blue_marked_sponge"),
        side_gap_target_detection="blue_sponge_marker",
        side_gap_target_roi="100,120,220,220",
        side_gap_blue_min_area=20.0,
        side_gap_blue_max_area=20000.0,
        gripper_tip_detection="red_marker",
        red_marker_min_area=20.0,
        red_marker_max_area=3000.0,
        red_marker_max_above_target_px=220.0,
        red_marker_max_below_target_px=80.0,
        previous_gripper_tip_center_xy=[156.0, 126.0],
    )

    assert result["side_target_detection"] == "blue_sponge_marker"
    assert result["side_target_box"] is not None
    assert result["side_target_center"] is not None
    assert result["side_gap_gripper_tip_detection"] == "red_marker"
    assert result["side_gripper_tip_center"] is not None
    assert result["gripper_tip_y"] == pytest.approx(126.5, abs=2.0)
    assert result["vertical_gap_px"] is not None
    assert result["side_horizontal_gap_px"] is not None
    assert result["side_horizontal_aligned"] is True
    assert result["side_grasp_x_range"] == [
        pytest.approx(float(result["side_target_box"][0]) - 40.0),
        pytest.approx(float(result["side_target_box"][2]) + 40.0),
    ]
    assert any(reason in {"too_far_below_target", "outside_target_x_range", "too_far_from_target_x"} for reason in result["side_gap_reject_reasons"])


def test_phase24_estimate_side_gap_from_image_rejects_far_above_red_box(tmp_path):
    image_path = tmp_path / "side_gap_red_far_above.png"
    image = Image.new("RGB", (320, 260), color=(235, 235, 235))
    draw = ImageDraw.Draw(image)
    draw.rectangle((120, 160, 200, 215), fill=(245, 245, 245))
    draw.rectangle((145, 170, 175, 202), fill=(40, 90, 220))
    draw.rectangle((148, 128, 164, 144), fill=(220, 20, 20))
    draw.rectangle((148, 0, 220, 30), fill=(220, 20, 20))
    image.save(image_path)

    result = so101_vlm_primitive_motion_module._estimate_side_gap_from_image(
        image_path,
        target_profile=so101_vlm_primitive_motion_module._resolve_target_profile("blue_marked_sponge"),
        side_gap_target_detection="blue_sponge_marker",
        side_gap_target_roi="100,140,220,240",
        side_gap_horizontal_margin_px=40.0,
        side_gap_blue_min_area=20.0,
        side_gap_blue_max_area=20000.0,
        gripper_tip_detection="red_marker",
        red_marker_min_area=20.0,
        red_marker_max_area=3000.0,
        red_marker_max_above_target_px=60.0,
        red_marker_max_below_target_px=80.0,
        previous_gripper_tip_center_xy=[156.0, 136.0],
    )

    assert result["side_gripper_tip_center"] is not None
    assert result["gripper_tip_y"] == pytest.approx(136.0, abs=10.0)
    assert "too_far_above_target" in result["side_gap_reject_reasons"]


def test_phase24_side_gap_post_stop_grasp_sequence_stops_without_close_on_detection_failure(tmp_path, monkeypatch):
    executed: list[str] = []

    def fake_capture(**kwargs):
        del kwargs
        return {
            "available": True,
            "image_path": str(tmp_path / "captures" / "side_gap_step_00_side_original.png"),
            "debug_image_path": "",
            "vertical_gap_px": None,
            "side_vertical_gap_px": None,
            "side_horizontal_gap_px": 0.0,
            "side_grasp_x_range": [80.0, 240.0],
            "side_horizontal_aligned": True,
            "side_gap_horizontal_margin_px": 40.0,
            "side_target_detection": "blue_sponge_marker",
            "side_target_box": [120, 150, 200, 205],
            "side_target_center": [160.0, 177.5],
            "side_target_top": 180.0,
            "side_target_bottom": 205.0,
            "target_top_y": None,
            "gripper_tip_x": None,
            "gripper_tip_y": None,
            "side_gripper_tip_center": None,
            "side_gripper_tip_box": None,
            "side_gap_gripper_tip_detection": "red_marker",
            "side_gap_reject_reasons": ["red_marker_not_detected"],
            "detection_confidence": 0.0,
        }

    def fake_execute(*, primitive, **kwargs):
        del kwargs
        executed.append(primitive)
        return {
            "primitive": primitive,
            "executed": True,
            "status": "ok",
            "state_before": None,
            "state_after": None,
            "execution_mode": "relative_delta",
            "motion_observation": {},
            "error": "",
            "primitive_source": "leader_recorded",
            "send_action_count": 1,
        }

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "_capture_side_gap_observation", fake_capture)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "_execute_post_stop_grasp_primitive", fake_execute)

    result = so101_vlm_primitive_motion_module._run_side_gap_post_stop_grasp_sequence(
        robot=object(),
        instruction="スポンジを取って",
        capture_dir=tmp_path / "captures",
        camera_role="overhead",
        camera_config=None,
        camera_index=None,
        camera_profile="overhead_only_vla_receiver",
        camera_profiles_path="configs/so101_lab/vlm_primitive/camera_profiles.json",
        geometry_camera="top",
        side_gap_camera_role="side",
        lower_primitives=["grasp_lower_stage1_v1"],
        target_gap_px=15.0,
        max_lower_steps=3,
        min_detection_confidence=0.5,
        debug=False,
        close_on_success=True,
        target_profile={"profile_name": "blue_marked_sponge"},
        preset_payload={"presets": {}},
        primitive_source="leader_recorded",
        absolute_pose_duration_s=0.01,
        absolute_pose_hold_s=0.0,
        absolute_pose_control_hz=20.0,
        absolute_pose_tolerance=None,
        absolute_pose_send_mode="interpolate",
        absolute_pose_wait_until_reached=False,
        absolute_pose_reach_tolerance=3.0,
        absolute_pose_max_wait_s=2.0,
        relative_delta_duration_s=0.0,
        relative_delta_control_hz=20.0,
    )

    assert executed == ["grasp_open_v1"]
    assert result["side_gap_stop_reason"] == "gripper_tip_detection_failed"
    assert result["side_gap_close_executed"] is False
    assert [item["primitive"] for item in result["post_stop_grasp_results"]] == ["grasp_open_v1"]


def test_phase24_estimate_side_gap_from_image_uses_target_box_overlap_for_horizontal_alignment(tmp_path):
    image_path = tmp_path / "side_gap_horizontal_range.png"
    image = Image.new("RGB", (320, 240), color=(235, 235, 235))
    draw = ImageDraw.Draw(image)
    draw.rectangle((120, 150, 200, 205), fill=(245, 245, 245))
    draw.rectangle((145, 160, 175, 192), fill=(40, 90, 220))
    draw.rectangle((110, 118, 126, 134), fill=(220, 20, 20))
    image.save(image_path)

    result = so101_vlm_primitive_motion_module._estimate_side_gap_from_image(
        image_path,
        target_profile=so101_vlm_primitive_motion_module._resolve_target_profile("blue_marked_sponge"),
        side_gap_target_detection="blue_sponge_marker",
        side_gap_target_roi="100,120,220,220",
        side_gap_horizontal_margin_px=10.0,
        side_gap_blue_min_area=20.0,
        side_gap_blue_max_area=20000.0,
        gripper_tip_detection="red_marker",
        red_marker_min_area=20.0,
        red_marker_max_area=3000.0,
        previous_gripper_tip_center_xy=None,
    )

    assert result["side_grasp_x_range"] == [134.0, 186.0]
    assert result["side_horizontal_aligned"] is False
    assert result["side_horizontal_gap_px"] == pytest.approx(16.0, abs=2.0)


def test_phase24_estimate_side_gap_from_image_debugs_white_tip_shape(tmp_path):
    image_path = tmp_path / "side_gap_white_tip.png"
    image = Image.new("RGB", (320, 240), color=(220, 220, 220))
    draw = ImageDraw.Draw(image)
    draw.rectangle((120, 150, 200, 205), fill=(245, 245, 245))
    draw.rectangle((145, 160, 175, 192), fill=(40, 90, 220))
    draw.rectangle((148, 118, 164, 134), fill=(220, 20, 20))
    draw.rectangle((132, 96, 144, 144), fill=(250, 250, 250))
    image.save(image_path)

    result = so101_vlm_primitive_motion_module._estimate_side_gap_from_image(
        image_path,
        target_profile=so101_vlm_primitive_motion_module._resolve_target_profile("blue_marked_sponge"),
        side_gap_target_detection="blue_sponge_marker",
        side_gap_target_roi="100,120,220,220",
        side_gap_horizontal_margin_px=40.0,
        side_gap_blue_min_area=20.0,
        side_gap_blue_max_area=20000.0,
        gripper_tip_detection="red_marker",
        debug_white_tip_shape=True,
        red_marker_min_area=20.0,
        red_marker_max_area=3000.0,
        previous_gripper_tip_center_xy=[156.0, 126.0],
    )

    assert result["side_gap_debug_white_tip_shape"] is True
    assert result["side_white_tip_candidates"]
    assert result["side_white_tip_box"] is not None
    assert result["side_white_tip_center"] is not None
    assert result["side_gripper_tip_center"] is not None


def test_phase24_side_gap_post_stop_grasp_sequence_uses_horizontal_alignment_flag(tmp_path, monkeypatch):
    executed: list[str] = []

    def fake_capture(**kwargs):
        del kwargs
        return {
            "available": True,
            "image_path": str(tmp_path / "captures" / "side_gap_step_00_side_original.png"),
            "debug_image_path": "",
            "vertical_gap_px": 10.0,
            "side_vertical_gap_px": 10.0,
            "side_horizontal_gap_px": 5.0,
            "side_grasp_x_range": [120.0, 200.0],
            "side_horizontal_aligned": False,
            "side_gap_horizontal_margin_px": 40.0,
            "side_target_detection": "blue_sponge_marker",
            "side_target_box": [120, 150, 200, 205],
            "side_target_center": [160.0, 177.5],
            "side_target_top": 180.0,
            "side_target_bottom": 205.0,
            "target_top_y": 180.0,
            "gripper_tip_x": 115.0,
            "gripper_tip_y": 170.0,
            "side_gripper_tip_center": [115.0, 170.0],
            "side_gripper_tip_box": [107, 162, 123, 178],
            "side_gap_gripper_tip_detection": "red_marker",
            "side_gap_reject_reasons": [],
            "detection_confidence": 1.0,
        }

    def fake_execute(*, primitive, **kwargs):
        del kwargs
        executed.append(primitive)
        return {
            "primitive": primitive,
            "executed": True,
            "status": "ok",
            "state_before": None,
            "state_after": None,
            "execution_mode": "relative_delta",
            "motion_observation": {},
            "error": "",
            "primitive_source": "leader_recorded",
            "send_action_count": 1,
        }

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "_capture_side_gap_observation", fake_capture)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "_execute_post_stop_grasp_primitive", fake_execute)

    result = so101_vlm_primitive_motion_module._run_side_gap_post_stop_grasp_sequence(
        robot=object(),
        instruction="スポンジを取って",
        capture_dir=tmp_path / "captures",
        camera_role="overhead",
        camera_config=None,
        camera_index=None,
        camera_profile="overhead_only_vla_receiver",
        camera_profiles_path="configs/so101_lab/vlm_primitive/camera_profiles.json",
        geometry_camera="top",
        side_gap_camera_role="side",
        lower_primitives=["grasp_lower_stage1_v1"],
        target_gap_px=15.0,
        max_lower_steps=3,
        min_detection_confidence=0.5,
        debug=False,
        close_on_success=True,
        side_gap_horizontal_margin_px=40.0,
        target_profile={"profile_name": "blue_marked_sponge"},
        preset_payload={"presets": {}},
        primitive_source="leader_recorded",
        absolute_pose_duration_s=0.01,
        absolute_pose_hold_s=0.0,
        absolute_pose_control_hz=20.0,
        absolute_pose_tolerance=None,
        absolute_pose_send_mode="interpolate",
        absolute_pose_wait_until_reached=False,
        absolute_pose_reach_tolerance=3.0,
        absolute_pose_max_wait_s=2.0,
        relative_delta_duration_s=0.0,
        relative_delta_control_hz=20.0,
    )

    assert executed == ["grasp_open_v1"]
    assert result["side_gap_stop_reason"] == "horizontal_misalignment"
    assert result["side_horizontal_aligned"] is False


def test_phase24_record_post_stop_grasp_primitive_from_stop_pose(tmp_path, monkeypatch):
    class FakeLeader:
        is_connected = False

        def __init__(self):
            self.index = 0
            self.samples = [
                {"shoulder_pan.pos": 0.0, "gripper.pos": 1.0},
                {"shoulder_pan.pos": 0.3, "gripper.pos": 1.0},
                {"shoulder_pan.pos": 0.6, "gripper.pos": 1.0},
            ]

        def connect(self, calibrate=False):
            del calibrate
            self.is_connected = True

        def get_action(self):
            value = self.samples[min(self.index, len(self.samples) - 1)]
            self.index += 1
            return dict(value)

        def disconnect(self):
            self.is_connected = False

    class FakeRobot:
        def get_observation(self):
            return {"shoulder_pan.pos": 10.0, "gripper.pos": 20.0}

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "make_teleoperator_from_config", lambda config: FakeLeader())
    monkeypatch.setattr(so101_vlm_primitive_motion_module.time, "sleep", lambda *_args, **_kwargs: None)

    summary, _, _ = so101_vlm_primitive_motion_module.record_post_stop_grasp_primitive_from_stop_pose(
        primitive_name="grasp_lower_small_v1",
        robot=FakeRobot(),
        leader_port="/dev/fake-leader",
        output_path=tmp_path / "post_stop_primitives.json",
        record_seconds=0.01,
        sample_hz=100.0,
        settle_s=0.0,
        record_run_dir=tmp_path / "record_run",
    )

    payload = json.loads((tmp_path / "post_stop_primitives.json").read_text(encoding="utf-8"))
    assert summary["primitive_name"] == "grasp_lower_small_v1"
    assert summary["source"] == "post_stop_leader_recorded"
    assert payload["presets"]["grasp_lower_small_v1"]["execution_mode"] == "relative_delta"
    assert payload["presets"]["grasp_lower_small_v1"]["post_stop_pose_recording"] is True
    assert payload["presets"]["grasp_lower_small_v1"]["deltas"] == [{"motor": "shoulder_pan", "delta": 0.6}]
    assert summary["follower_start_state"] == {"shoulder_pan": 10.0, "gripper": 20.0}
    assert summary["follower_end_state"] == {"shoulder_pan": 10.0, "gripper": 20.0}


def test_phase24_record_post_stop_grasp_primitive_teleop_mirror_uses_follower_deltas(tmp_path, monkeypatch):
    class FakeLeader:
        def __init__(self):
            self.is_connected = False
            self.index = 0
            self.samples = [
                {"gripper.pos": 10.0, "wrist_flex.pos": 50.0, "shoulder_lift.pos": 20.0, "elbow_flex.pos": 30.0},
                {"gripper.pos": 12.5, "wrist_flex.pos": 50.0, "shoulder_lift.pos": 20.0, "elbow_flex.pos": 30.0},
                {"gripper.pos": 14.0, "wrist_flex.pos": 50.0, "shoulder_lift.pos": 20.0, "elbow_flex.pos": 30.0},
            ]

        def connect(self, calibrate=False):
            del calibrate
            self.is_connected = True

        def get_action(self):
            value = self.samples[min(self.index, len(self.samples) - 1)]
            self.index += 1
            return dict(value)

        def disconnect(self):
            self.is_connected = False

    class FakeRobot:
        def __init__(self):
            self.state = {
                "shoulder_pan.pos": 100.0,
                "shoulder_lift.pos": 90.0,
                "elbow_flex.pos": 80.0,
                "wrist_flex.pos": 70.0,
                "wrist_roll.pos": 60.0,
                "gripper.pos": 30.0,
            }
            self.sent_actions: list[dict[str, float]] = []

        def get_observation(self):
            return dict(self.state)

        def send_action(self, action):
            self.sent_actions.append(dict(action))
            self.state.update(dict(action))

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "make_teleoperator_from_config", lambda config: FakeLeader())
    monkeypatch.setattr(so101_vlm_primitive_motion_module.time, "sleep", lambda *_args, **_kwargs: None)

    robot = FakeRobot()
    summary, _, _ = so101_vlm_primitive_motion_module.record_post_stop_grasp_primitive_from_stop_pose(
        primitive_name="grasp_open_v1",
        robot=robot,
        leader_port="/dev/fake-leader",
        output_path=tmp_path / "post_stop_primitives.json",
        record_mode="teleop_mirror",
        record_delay_s=0.0,
        record_seconds=0.02,
        sample_hz=100.0,
        settle_s=0.0,
        max_relative_delta=4.0,
        record_run_dir=tmp_path / "record_run_teleop",
    )

    payload = json.loads((tmp_path / "post_stop_primitives.json").read_text(encoding="utf-8"))
    primitive = payload["presets"]["grasp_open_v1"]
    assert summary["post_stop_grasp_recording_success"] is True
    assert summary["record_mode"] == "teleop_mirror"
    assert summary["teleop_mirror_enabled"] is True
    assert summary["teleop_mirror_allowed_motors"] == ["gripper"]
    assert summary["teleop_mirror_follower_start_state"]["gripper"] == 30.0
    assert summary["teleop_mirror_follower_end_state"]["gripper"] == 34.0
    assert summary["teleop_mirror_follower_deltas"] == [{"motor": "gripper", "delta": 4.0}]
    assert primitive["deltas"] == [{"motor": "gripper", "delta": 4.0}]
    assert primitive["record_mode"] == "post_stop_teleop_mirror"
    assert primitive["teleop_mirror_enabled"] is True
    assert robot.sent_actions
    assert all(set(action).issuperset({"gripper.pos"}) for action in robot.sent_actions)


def test_phase24_record_post_stop_grasp_primitive_applies_prefix_sequence_before_recording(tmp_path, monkeypatch):
    class FakeLeader:
        def __init__(self):
            self.is_connected = False
            self.index = 0
            self.samples = [
                {"gripper.pos": 10.0, "wrist_flex.pos": 50.0, "shoulder_lift.pos": 20.0, "elbow_flex.pos": 30.0},
                {"gripper.pos": 12.0, "wrist_flex.pos": 50.0, "shoulder_lift.pos": 20.0, "elbow_flex.pos": 30.0},
            ]

        def connect(self, calibrate=False):
            del calibrate
            self.is_connected = True

        def get_action(self):
            value = self.samples[min(self.index, len(self.samples) - 1)]
            self.index += 1
            return dict(value)

        def disconnect(self):
            self.is_connected = False

    class FakeRobot:
        def __init__(self):
            self.state = {
                "shoulder_pan.pos": 100.0,
                "shoulder_lift.pos": 90.0,
                "elbow_flex.pos": 80.0,
                "wrist_flex.pos": 70.0,
                "wrist_roll.pos": 60.0,
                "gripper.pos": 30.0,
            }
            self.sent_actions: list[dict[str, float]] = []

        def get_observation(self):
            return dict(self.state)

        def send_action(self, action):
            self.sent_actions.append(dict(action))
            self.state.update(dict(action))

    def fake_execute(robot, primitive, preset, **kwargs):
        del preset, kwargs
        before = so101_vlm_primitive_motion_module.snapshot_robot_state(robot)
        robot.state["gripper.pos"] = 35.0
        after = so101_vlm_primitive_motion_module.snapshot_robot_state(robot)
        return {
            "current_state_before": before,
            "current_state_after": after,
            "motion_observation": {
                "state_before": before["state_values"],
                "state_after": after["state_values"],
                "state_keys": before["state_keys"],
                "state_delta_l2": 5.0,
                "state_delta_abs_max": 5.0,
                "motion_too_small": False,
                "motion_observable_candidate": True,
                "motion_observable_note": "",
            },
        }

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "make_teleoperator_from_config", lambda config: FakeLeader())
    monkeypatch.setattr(so101_vlm_primitive_motion_module.time, "sleep", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "execute_primitive_preset_motion", fake_execute)

    robot = FakeRobot()
    summary, _, _ = so101_vlm_primitive_motion_module.record_post_stop_grasp_primitive_from_stop_pose(
        primitive_name="grasp_close_v1",
        robot=robot,
        leader_port="/dev/fake-leader",
        output_path=tmp_path / "post_stop_primitives_prefix.json",
        record_mode="teleop_mirror",
        prefix_primitives="grasp_open_v1",
        preset_payload={"presets": {"grasp_open_v1": {"enabled": True, "execution_mode": "relative_delta", "deltas": [{"motor": "gripper", "delta": 1.0}], "repeat": 1, "settle_s": 0.0}}},
        record_seconds=0.01,
        sample_hz=100.0,
        settle_s=0.0,
        max_relative_delta=4.0,
        record_run_dir=tmp_path / "record_run_prefix",
    )

    assert summary["post_stop_grasp_record_prefix_primitives"] == ["grasp_open_v1"]
    assert summary["post_stop_grasp_record_prefix_success"] is True
    assert summary["post_stop_grasp_record_prefix_results"][0]["primitive"] == "grasp_open_v1"
    assert summary["post_stop_grasp_record_prefix_results"][0]["status"] == "ok"
    assert summary["post_stop_grasp_record_start_after_prefix_state"]["gripper"] == 35.0
    assert summary["teleop_mirror_follower_start_state"]["gripper"] == 35.0


def test_phase24_fixed_approach_shortcut_reaches_ready_for_grasp_and_starts_recording(tmp_path, monkeypatch):
    catalog = {
        "version": "v1",
        "presets": {
            "reach_start_pose_pen_v1": {
                "enabled": True,
                "execution_mode": "absolute_pose",
                "target_state": {"joint1.pos": 0.0},
                "repeat": 1,
                "settle_s": 0.0,
            },
            "move_forward_tiny": {
                "enabled": True,
                "execution_mode": "relative_delta",
                "deltas": [{"motor": "shoulder_lift", "delta": 1.0}],
                "repeat": 1,
                "settle_s": 0.0,
            },
        },
    }
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")

    class FakeExecutor:
        def ensure_connected(self):
            return self

        def get_observation(self):
            return {"joint1.pos": 1.0}

        def send_action(self, action):
            del action

        def disconnect(self):
            return None

    executed_primitives: list[str] = []

    def fake_execute(robot, primitive, preset, **kwargs):
        del robot, preset, kwargs
        executed_primitives.append(primitive)
        return {
            "repeat": 1,
            "settle_s": 0.0,
            "absolute_pose_duration_s": None,
            "absolute_pose_hold_s": None,
            "absolute_pose_control_hz": None,
            "absolute_pose_tolerance": None,
            "absolute_pose_send_mode": None,
            "absolute_pose_wait_until_reached": None,
            "absolute_pose_reached": None,
            "absolute_pose_reach_wait_s": None,
            "absolute_pose_reach_tolerance": None,
            "absolute_pose_max_wait_s": None,
            "absolute_pose_abs_error_after_wait": None,
            "absolute_pose_direct_sent": None,
            "absolute_pose_duration_ignored": None,
            "relative_delta_duration_s": 0.0,
            "relative_delta_control_hz": 20.0,
            "command_delta": [],
            "command_sequence": [{"joint1.pos": 1.0}],
            "target_state": {"joint1.pos": 1.0},
            "action_to_send": {"joint1.pos": 1.0},
            "current_state_before": {"state_keys": ["joint1.pos"], "state_values": [1.0]},
            "current_state_after": {"state_keys": ["joint1.pos"], "state_values": [1.0]},
            "abs_error_before": {},
            "abs_error_after_move": {},
            "abs_error_after_hold": {},
            "abs_error_after": {},
            "motor_filter_applied": False,
            "send_action_count": 1,
            "move_send_action_count": 0,
            "hold_send_action_count": 0,
            "relative_delta_send_action_count": 1,
            "relative_delta_first_action_sent_at": None,
            "relative_delta_last_action_sent_at": None,
            "current_state_before_relative": {"state_keys": ["joint1.pos"], "state_values": [1.0]},
            "current_state_after_relative": {"state_keys": ["joint1.pos"], "state_values": [1.0]},
            "abs_error_after_relative": {},
            "action_before_lock": {"joint1.pos": 1.0},
            "action_after_lock": {"joint1.pos": 1.0},
            "lock_applied": False,
            "lock_skipped_reason": "",
            "first_action_sent_at": None,
            "last_action_sent_at": None,
            "observed_state_samples": 1,
            "max_abs_error_joint_before": {"joint": "", "value": None},
            "max_abs_error_joint_after": {"joint": "", "value": None},
            "per_joint_error_before": {},
            "per_joint_error_after": {},
            "motion_observation": {
                "state_before": [1.0],
                "state_after": [1.0],
                "state_keys": ["joint1.pos"],
                "state_delta_l2": 1.0,
                "state_delta_abs_max": 1.0,
                "motion_too_small": False,
                "motion_observable_candidate": True,
                "motion_observable_note": "",
            },
            "execution_mode": "absolute_pose" if primitive == "reach_start_pose_pen_v1" else "relative_delta",
        }

    recording_calls: list[dict[str, object]] = []

    def fake_record(**kwargs):
        recording_calls.append(kwargs)
        return (
            {
                "post_stop_grasp_recording_success": True,
                "post_stop_grasp_recording_skipped_reason": "",
                "post_stop_grasp_record_mode": "teleop_mirror",
                "teleop_mirror_enabled": True,
                "teleop_mirror_allowed_motors": ["gripper"],
                "teleop_mirror_follower_start_state": {"joint1": 1.0},
                "teleop_mirror_follower_end_state": {"joint1": 1.0},
                "teleop_mirror_follower_deltas": [],
                "post_stop_grasp_record_prefix_primitives": [],
                "post_stop_grasp_record_prefix_results": [],
                "post_stop_grasp_record_prefix_success": True,
                "post_stop_grasp_record_start_after_prefix_state": {"joint1": 1.0},
            },
            tmp_path / "recording_summary.json",
            tmp_path / "recording_summary.md",
        )

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "LeRobotSOARMExecutor", lambda **kwargs: FakeExecutor())
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "execute_primitive_preset_motion", fake_execute)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "record_post_stop_grasp_primitive_from_stop_pose", fake_record)
    monkeypatch.setattr(so101_vlm_primitive_motion_module.time, "sleep", lambda *_args, **_kwargs: None)

    summary, _, _ = run_so101_vlm_primitive_reach_module.run_so101_vlm_primitive_reach(
        instruction="record grasp primitive",
        target_name="blue marked sponge",
        primitive_source="leader_recorded",
        leader_primitive_path=catalog_path,
        pre_primitive="reach_start_pose_pen_v1",
        selection_mode="vector_policy",
        approach_mode="fixed_sequence",
        fixed_approach_primitives="move_forward_tiny,move_forward_tiny",
        fixed_approach_assume_ready=True,
        record_post_stop_grasp_primitive="grasp_open_v1",
        post_stop_grasp_record_mode="teleop_mirror",
        dry_run=False,
        hold_after_stop=True,
        stop_hold_s=0.0,
        i_understand_this_will_move_robot=True,
        leader_port="/dev/fake-leader",
        log_dir=tmp_path / "fixed_approach_shortcut",
    )

    assert summary["approach_mode"] == "fixed_sequence"
    assert summary["fixed_approach_primitives"] == ["move_forward_tiny", "move_forward_tiny"]
    assert summary["fixed_approach_assume_ready"] is True
    assert len(summary["fixed_approach_results"]) == 2
    assert summary["ready_for_grasp"] is True
    assert summary["final_stop_reason"] == "fixed_approach_completed"
    assert summary["final_hold_after_stop"] is True
    assert executed_primitives[:3] == ["reach_start_pose_pen_v1", "move_forward_tiny", "move_forward_tiny"]
    assert recording_calls


def test_phase24_vector_calibration_validate_resolves_pre_primitive_from_target_profile(tmp_path):
    catalog = {
        "version": "v1",
        "presets": {
            "reach_start_pose_pen_v1": {"enabled": True, "execution_mode": "absolute_pose", "target_state": {"joint.pos": 1.0}},
            "move_forward_tiny": {"enabled": True, "execution_mode": "relative_delta", "deltas": [{"motor": "shoulder_pan", "delta": 1.0}]},
            "move_left_small": {"enabled": True, "execution_mode": "relative_delta", "deltas": [{"motor": "shoulder_pan", "delta": 1.0}]},
            "move_right_small": {"enabled": True, "execution_mode": "relative_delta", "deltas": [{"motor": "shoulder_pan", "delta": 1.0}]},
        },
    }
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")

    summary, _, _ = run_so101_vlm_primitive_reach_module.run_so101_vlm_primitive_reach(
        instruction="calibrate vectors",
        target_name="blue marked sponge",
        leader_primitive_path=catalog_path,
        primitive_source="leader_recorded",
        selection_mode="vector_policy",
        calibrate_primitive_image_vectors=True,
        validate_calibration_config=True,
        target_profile_name="blue_marked_sponge",
        pre_primitive=None,
        calibration_primitives="move_forward_tiny,move_left_small,move_right_small",
        primitive_vector_map_output=tmp_path / "vectors.json",
        dry_run=True,
        log_dir=tmp_path / "validate_target_profile",
    )

    assert summary["resolved_pre_primitive"] == "reach_start_pose_pen_v1"
    assert summary["resolved_pre_primitive_source"] == "target_profile.calibration_pre_primitive"
    assert summary["calibration_config_valid"] is True


def test_phase24_vector_calibration_validate_resolves_pre_primitive_from_vector_map(tmp_path):
    catalog = {
        "version": "v1",
        "presets": {
            "reach_start_pose_map_v1": {"enabled": True, "execution_mode": "absolute_pose", "target_state": {"joint.pos": 1.0}},
            "move_forward_tiny": {"enabled": True, "execution_mode": "relative_delta", "deltas": [{"motor": "shoulder_pan", "delta": 1.0}]},
        },
    }
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")
    target_profiles_path = tmp_path / "target_profiles.json"
    target_profiles_path.write_text(
        json.dumps(
            {
                "default_target_profile": "custom",
                "profiles": {
                    "custom": {"target_label": "custom object"}
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    vector_map_path = tmp_path / "vectors.json"
    vector_map_path.write_text(
        json.dumps({"version": "v1", "pre_primitive": "reach_start_pose_map_v1", "vectors": {}}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    summary, _, _ = run_so101_vlm_primitive_reach_module.run_so101_vlm_primitive_reach(
        instruction="calibrate vectors",
        target_name="custom",
        leader_primitive_path=catalog_path,
        primitive_source="leader_recorded",
        selection_mode="vector_policy",
        calibrate_primitive_image_vectors=True,
        validate_calibration_config=True,
        target_profile_name="custom",
        target_profiles_path=target_profiles_path,
        primitive_vector_map_path=vector_map_path,
        calibration_primitives="move_forward_tiny",
        primitive_vector_map_output=tmp_path / "vectors_out.json",
        dry_run=True,
        log_dir=tmp_path / "validate_vector_map",
    )

    assert summary["resolved_pre_primitive"] == "reach_start_pose_map_v1"
    assert summary["resolved_pre_primitive_source"] == "primitive_vector_map"
    assert summary["calibration_config_valid"] is True


def test_phase24_vector_calibration_validate_errors_when_no_pre_primitive_source(tmp_path):
    catalog = {
        "version": "v1",
        "presets": {
            "move_forward_tiny": {"enabled": True, "execution_mode": "relative_delta", "deltas": [{"motor": "shoulder_pan", "delta": 1.0}]},
        },
    }
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")
    target_profiles_path = tmp_path / "target_profiles.json"
    target_profiles_path.write_text(
        json.dumps(
            {
                "default_target_profile": "custom",
                "profiles": {"custom": {"target_label": "custom object"}},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    summary, _, _ = run_so101_vlm_primitive_reach_module.run_so101_vlm_primitive_reach(
        instruction="calibrate vectors",
        target_name="custom",
        leader_primitive_path=catalog_path,
        primitive_source="leader_recorded",
        selection_mode="vector_policy",
        calibrate_primitive_image_vectors=True,
        validate_calibration_config=True,
        target_profile_name="custom",
        target_profiles_path=target_profiles_path,
        calibration_primitives="move_forward_tiny",
        primitive_vector_map_output=tmp_path / "vectors_out.json",
        dry_run=True,
        log_dir=tmp_path / "validate_no_pre",
    )

    assert summary["resolved_pre_primitive"] == ""
    assert summary["calibration_config_valid"] is False
    assert any("resolved_pre_primitive is required" in error for error in summary["calibration_config_errors"])


def test_phase24_vector_calibration_validation_rejects_grasp_like_primitives():
    validation = so101_vlm_primitive_motion_module._validate_vector_policy_calibration_config(
        resolved_pre_primitive="reach_start_pose_pen_v1",
        resolved_pre_primitive_source="target_profile.calibration_pre_primitive",
        target_profile_name="blue_marked_sponge",
        calibration_primitives=["move_left_small", "close_gripper"],
        preset_payload={
            "presets": {
                "reach_start_pose_pen_v1": {"enabled": True, "execution_mode": "absolute_pose"},
                "move_left_small": {"enabled": True, "execution_mode": "relative_delta"},
                "close_gripper": {"enabled": True, "execution_mode": "relative_delta"},
            }
        },
        camera_profile="overhead_only_vla_receiver",
        geometry_camera="top",
        target_lock_timing="before_pre_primitive",
        vector_map_output_path="vectors.json",
    )

    assert validation["calibration_config_valid"] is False
    assert validation["calibration_primitives_filtered"] == ["move_left_small"]
    assert any("close_gripper" in error for error in validation["calibration_config_errors"])


def test_phase24_vector_calibration_returns_to_pre_primitive_for_each_primitive(tmp_path, monkeypatch):
    call_order: list[str] = []

    def fake_live_grounding(*, scene_name_override=None, **kwargs):
        del kwargs
        if scene_name_override == "pre_target_lock":
            return {"pen_candidate_valid": True, "selected_pen_bbox_xyxy": [90, 90, 120, 120], "selected_pen_center_xy": [105.0, 105.0], "vlm_pen_candidate_confidence": 0.9}, tmp_path / "g0.json", tmp_path / "g0.md"
        marker = [100.0, 100.0] if str(scene_name_override).endswith("_before") else [110.0, 102.0]
        return {"selected_gripper_marker_center_xy": marker}, tmp_path / "g1.json", tmp_path / "g1.md"

    def fake_execute(robot, primitive, preset, **kwargs):
        del robot, preset, kwargs
        call_order.append(primitive)
        return {"target_state": {"joint.pos": 1.0}}

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "_load_live_grounding_summary", fake_live_grounding)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "execute_primitive_preset_motion", fake_execute)

    summary, _, _ = so101_vlm_primitive_motion_module._run_vector_policy_calibration(
        instruction="calibrate",
        target_name="blue marked sponge",
        max_steps=2,
        confidence_threshold=0.6,
        run_dir=tmp_path,
        preset_payload={
            "presets": {
                "reach_start_pose_pen_v1": {"enabled": True, "execution_mode": "absolute_pose"},
                "move_left_small": {"enabled": True, "execution_mode": "relative_delta"},
                "move_right_small": {"enabled": True, "execution_mode": "relative_delta"},
            }
        },
        resolved_pre_primitive="reach_start_pose_pen_v1",
        resolved_pre_primitive_source="target_profile.calibration_pre_primitive",
        pre_primitive_preset={"enabled": True, "execution_mode": "absolute_pose"},
        calibration_primitives=["move_left_small", "move_right_small"],
        calibration_config={"calibration_config_valid": True, "calibration_config_errors": [], "calibration_config_warnings": []},
        calibration_return_to_pre_primitive=True,
        primitive_vector_map_output=tmp_path / "vectors.json",
        robot=object(),
        camera_role="overhead",
        camera_config=None,
        camera_index=None,
        camera_profile="overhead_only_vla_receiver",
        camera_profiles_path=None,
        geometry_camera="top",
        vlm_selection_frequency="init_only",
        force_reobserve=False,
        marker_lost_reacquire_steps=2,
        marker_jump_threshold_px=250.0,
        tracking_confidence_threshold=0.5,
        vlm_backend="mock",
        vlm_config_path=None,
        ollama_endpoint=None,
        vlm_model=None,
        scene_observer_image_mode="original",
        target_profile_name="blue_marked_sponge",
        target_profiles_path=None,
        pen_candidate_confidence_threshold=0.65,
        gripper_marker_candidate_confidence_threshold=0.65,
        absolute_pose_duration_s=0.0,
        absolute_pose_hold_s=0.0,
        absolute_pose_control_hz=20.0,
        absolute_pose_tolerance=None,
        absolute_pose_send_mode="interpolate",
        absolute_pose_wait_until_reached=False,
        absolute_pose_reach_tolerance=3.0,
        absolute_pose_max_wait_s=2.0,
        relative_delta_duration_s=0.0,
        relative_delta_control_hz=20.0,
    )

    assert call_order == [
        "reach_start_pose_pen_v1",
        "move_left_small",
        "reach_start_pose_pen_v1",
        "reach_start_pose_pen_v1",
        "move_right_small",
        "reach_start_pose_pen_v1",
    ]
    assert summary["primitive_sequence"] == ["move_left_small", "move_right_small"]
    assert summary["calibration_results"][0]["returned_to_pre_primitive"] is True
    assert summary["calibration_results"][0]["calibration_primitive"] == "move_left_small"
    assert summary["calibration_results"][0]["executed_primitive_name"] == "move_left_small"
    assert summary["calibration_results"][0]["vector_map_key"] == "move_left_small"
    assert summary["calibration_results"][0]["primitive_name_mismatch"] is False
    assert summary["primitive_vector_map"]["vectors"]["move_left_small"] == {"marker_dx_px": 10.0, "marker_dy_px": 2.0}


def test_phase24_build_calibration_result_record_flags_name_mismatch():
    result = so101_vlm_primitive_motion_module._build_calibration_result_record(
        calibration_primitive="move_forward_tiny",
        executed_primitive_name="move_left_small",
        vector_map_key="move_left_small",
        returned_to_pre_primitive=True,
        marker_before_xy=[100.0, 100.0],
        marker_after_xy=[110.0, 105.0],
        marker_dx_px=10.0,
        marker_dy_px=5.0,
        vector_recorded=True,
        skip_reason="",
    )

    assert result["calibration_primitive"] == "move_forward_tiny"
    assert result["executed_primitive_name"] == "move_left_small"
    assert result["vector_map_key"] == "move_left_small"
    assert result["primitive_name_mismatch"] is True


def test_phase24_vlm_primitive_reach_state_machine_selection_mode(tmp_path, monkeypatch):
    catalog_payload = json.loads(Path("configs/so101_lab/vlm_primitive/leader_recorded_primitives.json").read_text(encoding="utf-8"))
    for primitive_name, delta in {
        "open_gripper": [{"motor": "gripper", "delta": 2.0}],
        "wrist_down_small": [{"motor": "wrist_flex", "delta": -8.0}],
        "close_gripper": [{"motor": "gripper", "delta": -6.0}],
        "lift_after_grasp_small": [{"motor": "shoulder_lift", "delta": -6.0}],
    }.items():
        catalog_payload["presets"][primitive_name] = {
            "enabled": True,
            "source": "leader_recorded",
            "execution_mode": "relative_delta",
            "record_mode": "start_end_delta",
            "record_seconds": 0.2,
            "sample_hz": 5.0,
            "repeat": 1,
            "settle_s": 0.0,
            "deltas": delta,
            "human_note": primitive_name,
            "recorded_at": "2026-06-24T00:00:00",
            "sample_count": 2,
        }
    catalog_payload["presets"]["move_forward_small"]["enabled"] = True
    catalog_path = tmp_path / "vlm_primitive_catalog_state_machine.json"
    catalog_path.write_text(json.dumps(catalog_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    grounding_payload = {
        "phase": "grounding_live_scene_observer",
        "grounding_phase": "live_camera_scene_observer",
        "grounding_dry_run": False,
        "instruction": "penを取って",
        "requested_target_name": "pen",
        "raw_target_name": "pen",
        "normalized_target_name": "pen",
        "target_name_match": True,
        "instruction_target_match": True,
        "instruction_target_expected": "pen",
        "target_visible": True,
        "confidence": 0.82,
        "target_location": "center",
        "target_grid": {"x": 0.0, "y": 0.0, "x_label": "center", "y_label": "center"},
        "max_steps": 5,
        "confidence_threshold": 0.6,
        "steps_evaluated": 1,
        "final_selected_primitive": "centered_candidate",
        "primitive_sequence": ["centered_candidate"],
        "target_reached_candidate": True,
        "completed": False,
        "dry_run": False,
        "executed": True,
        "image_path": str(tmp_path / "captures" / "step_000.png"),
        "capture_path": str(tmp_path / "captures" / "step_000.png"),
        "camera_index": 1,
        "grounding_error": "",
    }
    grounding_summary_path = tmp_path / "grounding_state_machine" / "summary.json"
    grounding_summary_path.parent.mkdir(parents=True, exist_ok=True)
    grounding_summary_path.write_text(json.dumps(grounding_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    grounding_markdown_path = tmp_path / "grounding_state_machine" / "summary.md"
    grounding_markdown_path.write_text("# grounding\n", encoding="utf-8")
    live_grounding_calls = {"count": 0}

    def fake_live_grounding(
        *,
        instruction,
        target_name,
        max_steps,
        confidence_threshold,
        grounding_log_dir,
        capture_dir,
        step_index,
        camera_role,
        camera_config,
        camera_index,
        vlm_backend,
        vlm_config_path,
        ollama_endpoint,
        vlm_model,
        scene_observer_image_mode,
    ):
        del instruction, target_name, max_steps, confidence_threshold, grounding_log_dir, capture_dir, camera_role, camera_config, camera_index, vlm_backend, vlm_config_path, ollama_endpoint, vlm_model, scene_observer_image_mode
        live_grounding_calls["count"] += 1
        payload = dict(grounding_payload)
        payload["image_path"] = str(tmp_path / "captures" / f"step_{step_index:03d}.png")
        payload["capture_path"] = payload["image_path"]
        return payload, grounding_summary_path, grounding_markdown_path

    class FakeRobot:
        def __init__(self):
            self.is_connected = False
            self.state = {
                "shoulder_pan.pos": 100.0,
                "shoulder_lift.pos": 90.0,
                "elbow_flex.pos": 80.0,
                "wrist_flex.pos": 70.0,
                "wrist_roll.pos": 60.0,
                "gripper.pos": 30.0,
            }
            self.sent_actions = []

        def connect(self, calibrate=False):
            del calibrate
            self.is_connected = True

        def disconnect(self):
            self.is_connected = False

        def get_observation(self):
            return dict(self.state)

        def send_action(self, action):
            self.sent_actions.append(dict(action))
            self.state.update(action)
            return dict(self.state)

    class FakeExecutor:
        def __init__(self, *args, **kwargs):
            del args, kwargs
            self.robot = FakeRobot()

        def ensure_connected(self):
            self.robot.connect()
            return self.robot

        def disconnect(self):
            self.robot.disconnect()

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "_load_live_grounding_summary", fake_live_grounding)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "LeRobotSOARMExecutor", FakeExecutor)
    monkeypatch.setattr(so101_vlm_primitive_motion_module.time, "sleep", lambda *_args, **_kwargs: None)

    summary, _, _ = run_so101_vlm_primitive_reach_module.run_so101_vlm_primitive_reach(
        instruction="penを取って",
        target_name="pen",
        max_steps=6,
        confidence_threshold=0.6,
        primitive_source="leader_recorded",
        leader_primitive_path=catalog_path,
        selection_mode="state_machine",
        dry_run=False,
        i_understand_this_will_move_robot=True,
        log_dir=tmp_path / "primitive_reach_state_machine",
    )

    metadata = json.loads((Path(summary["run_dir"]) / "metadata.json").read_text(encoding="utf-8"))
    assert summary["selection_mode"] == "state_machine"
    assert summary["primitive_sequence"] == [
        "open_gripper",
        "wrist_down_small",
        "close_gripper",
        "lift_after_grasp_small",
    ]
    assert "centered_candidate" not in summary["primitive_sequence"]
    assert summary["grasp_attempted"] is True
    assert summary["completed"] is True
    assert summary["state_machine_selected_primitive"] == "lift_after_grasp_small"
    assert summary["state_machine_reason"]
    assert summary["grounding_phase"] == "live_camera_scene_observer"
    assert summary["grounding_dry_run"] is False
    assert summary["image_path"].endswith("step_004.png")
    assert summary["capture_path"].endswith("step_004.png")
    assert summary["camera_index"] == 1
    assert summary["wrist_motor_block_visible"] is False
    assert summary["wrist_motor_relative_position"] == "unknown"
    assert summary["wrist_motor_distance_band"] == "unknown"
    assert summary["wrist_motor_over_target_band"] is False
    assert summary["wrist_motor_centered_on_target_band"] is False
    assert summary["target_band_occluded_by_robot"] == "unknown"
    assert summary["gripper_tip_relation_to_target_band"] == "unknown"
    assert summary["pregrasp_ready_rule_candidate"] is False
    assert live_grounding_calls["count"] >= 4
    assert metadata["steps"][0]["state_machine_selected_primitive"] == "open_gripper"
    assert metadata["steps"][0]["grounding_phase"] == "live_camera_scene_observer"
    assert metadata["steps"][0]["grounding_dry_run"] is False
    assert metadata["steps"][0]["image_path"].endswith("step_000.png")
    assert metadata["steps"][0]["wrist_motor_block_visible"] is False
    assert metadata["steps"][0]["wrist_motor_relative_position"] == "unknown"
    assert metadata["steps"][0]["wrist_motor_distance_band"] == "unknown"
    assert metadata["steps"][0]["wrist_motor_over_target_band"] is False
    assert metadata["steps"][0]["target_band_occluded_by_robot"] == "unknown"
    assert metadata["steps"][0]["gripper_tip_relation_to_target_band"] == "unknown"
    assert metadata["steps"][0]["pregrasp_ready_rule_candidate"] is False
    assert metadata["steps"][1]["state_machine_selected_primitive"] == "wrist_down_small"
    assert metadata["steps"][2]["state_machine_selected_primitive"] == "close_gripper"
    assert metadata["steps"][2]["grasp_attempted"] is True
    assert metadata["steps"][3]["state_machine_selected_primitive"] == "lift_after_grasp_small"
    assert metadata["steps"][3]["execution"]["status"] == "ok"


def test_phase24_pregrasp_geometry_guidance_prefers_forward_when_marker_is_above_target():
    result = so101_vlm_primitive_motion_module._compute_pregrasp_geometry_guidance(
        grounding_summary={
            "pen_candidate_valid": True,
            "gripper_marker_candidate_valid": True,
            "selected_pen_center_xy": [100.0, 100.0],
            "selected_gripper_marker_center_xy": [110.0, 10.0],
            "selected_pen_bbox_xyxy": [80, 90, 120, 110],
        },
        image_width=320,
        image_height=240,
        pregrasp_overlap_margin_x_px=10,
        pregrasp_overlap_margin_y_px=20,
    )

    assert result["pregrasp_geometry_valid"] is True
    assert result["selected_geometry_action"] == "move_forward_tiny"
    assert result["pregrasp_dx_px"] == 10.0
    assert result["pregrasp_dy_px"] == -90.0
    assert result["y_align_threshold_px"] == 80


def test_phase24_pregrasp_geometry_guidance_prefers_left_correction_after_y_alignment():
    result = so101_vlm_primitive_motion_module._compute_pregrasp_geometry_guidance(
        grounding_summary={
            "pen_candidate_valid": True,
            "gripper_marker_candidate_valid": True,
            "selected_pen_center_xy": [100.0, 100.0],
            "selected_gripper_marker_center_xy": [230.0, 120.0],
            "selected_pen_bbox_xyxy": [80, 90, 120, 110],
        },
        image_width=320,
        image_height=240,
    )

    assert result["pregrasp_geometry_valid"] is True
    assert result["selected_geometry_action"] == "move_left_tiny"
    assert result["pregrasp_dx_px"] == 130.0
    assert result["pregrasp_dy_px"] == 20.0
    assert result["gripper_marker_center_inside_expanded_pen_bbox"] is False


def test_phase24_pregrasp_geometry_guidance_does_not_stop_on_expanded_bbox_alone():
    result = so101_vlm_primitive_motion_module._compute_pregrasp_geometry_guidance(
        grounding_summary={
            "pen_candidate_valid": True,
            "gripper_marker_candidate_valid": True,
            "selected_pen_center_xy": [100.0, 100.0],
            "selected_gripper_marker_center_xy": [140.0, 160.0],
            "selected_pen_bbox_xyxy": [90, 90, 120, 120],
        },
        image_width=320,
        image_height=240,
        pregrasp_overlap_margin_x_px=45,
        pregrasp_overlap_margin_y_px=80,
        stop_dx_threshold_px=20,
        stop_dy_threshold_px=20,
    )

    assert result["inside_expanded_bbox"] is True
    assert result["center_stop_condition_met"] is False
    assert result["selected_geometry_action"] == "move_forward_tiny"
    assert result["state_machine_stop_reason"] == ""
    assert result["gripper_marker_center_inside_expanded_pen_bbox"] is True


def test_phase24_pregrasp_geometry_guidance_stops_when_center_threshold_is_met():
    result = so101_vlm_primitive_motion_module._compute_pregrasp_geometry_guidance(
        grounding_summary={
            "pen_candidate_valid": True,
            "gripper_marker_candidate_valid": True,
            "selected_pen_center_xy": [100.0, 100.0],
            "selected_gripper_marker_center_xy": [110.0, 110.0],
            "selected_pen_bbox_xyxy": [90, 90, 120, 120],
        },
        image_width=320,
        image_height=240,
        pregrasp_overlap_margin_x_px=45,
        pregrasp_overlap_margin_y_px=80,
        stop_dx_threshold_px=45,
        stop_dy_threshold_px=80,
    )

    assert result["inside_expanded_bbox"] is True
    assert result["center_stop_condition_met"] is True
    assert result["selected_geometry_action"] == "stop"
    assert result["state_machine_stop_reason"] == "pregrasp_geometry_reached"


def test_phase24_pregrasp_geometry_guidance_stops_when_marker_passed_target_y():
    result = so101_vlm_primitive_motion_module._compute_pregrasp_geometry_guidance(
        grounding_summary={
            "pen_candidate_valid": True,
            "gripper_marker_candidate_valid": True,
            "selected_pen_center_xy": [100.0, 100.0],
            "selected_gripper_marker_center_xy": [106.0, 220.0],
            "selected_pen_bbox_xyxy": [90, 90, 120, 120],
        },
        image_width=320,
        image_height=240,
        pregrasp_overlap_margin_x_px=10,
        pregrasp_overlap_margin_y_px=20,
    )

    assert result["selected_geometry_action"] == "stop"
    assert result["state_machine_stop_reason"] == "pregrasp_geometry_marker_passed_target_y"
    assert result["marker_passed_target_y"] is True


def test_phase24_state_machine_uses_geometry_selected_action_before_grasp_phase():
    catalog_payload = {
        "presets": {
            "move_forward_tiny": {"enabled": True},
            "move_forward_small": {"enabled": True},
            "stop": {"enabled": True},
            "open_gripper": {"enabled": True},
        }
    }

    selected = so101_vlm_primitive_motion_module._select_state_machine_step(
        grounding_summary={
            "selected_geometry_action": "move_forward_tiny",
            "pregrasp_geometry_reason": "geometry-guided forward approach",
            "state_machine_stop_reason": "",
            "target_visible": True,
            "target_grid": {"x_label": "center", "y_label": "center"},
            "confidence": 0.9,
        },
        executed_primitives=[],
        preset_payload=catalog_payload,
    )

    assert selected["selected_primitive"] == "move_forward_tiny"
    assert selected["state_machine_phase"] == "pregrasp_geometry_move_forward_tiny"
    assert selected["completed"] is False


def test_phase24_locked_target_state_is_initialized_from_first_valid_pen():
    locked = so101_vlm_primitive_motion_module._update_locked_target_state(
        grounding_summary={
            "pen_candidate_valid": True,
            "selected_pen_bbox_xyxy": [90, 90, 120, 120],
            "selected_pen_center_xy": [105.0, 105.0],
            "vlm_pen_candidate_confidence": 0.91,
        },
        locked_target_state={},
        step_index=0,
        static_target=True,
    )

    assert locked["locked_target_active"] is True
    assert locked["locked_target_bbox_xyxy"] == [90, 90, 120, 120]
    assert locked["locked_target_center_xy"] == [105.0, 105.0]
    assert locked["locked_target_source_step"] == 0
    assert locked["locked_target_confidence"] == 0.91


def test_phase24_geometry_can_use_locked_target_when_pen_is_temporarily_occluded():
    guidance = so101_vlm_primitive_motion_module._apply_locked_target_geometry_guidance(
        grounding_summary={
            "pen_candidate_valid": False,
            "gripper_marker_candidate_valid": True,
            "selected_pen_center_xy": None,
            "selected_pen_bbox_xyxy": None,
            "selected_gripper_marker_center_xy": [250.0, 210.0],
            "pregrasp_geometry_reason": "",
        },
        locked_target_state={
            "locked_target_bbox_xyxy": [100, 100, 140, 130],
            "locked_target_center_xy": [120.0, 115.0],
            "locked_target_source_step": 0,
            "locked_target_confidence": 0.88,
            "locked_target_active": True,
        },
        image_width=320,
        image_height=240,
        static_target=True,
    )

    assert guidance["locked_target_active"] is True
    assert guidance["geometry_uses_locked_target"] is True
    assert guidance["target_temporarily_occluded"] is True
    assert guidance["selected_geometry_action"] == "stop"
    assert guidance["marker_passed_target_y"] is True
    assert guidance["pregrasp_geometry_valid"] is True


def test_phase24_locked_target_geometry_guidance_stops_when_target_lock_missing():
    guidance = so101_vlm_primitive_motion_module._apply_locked_target_geometry_guidance(
        grounding_summary={
            "pen_candidate_valid": False,
            "gripper_marker_candidate_valid": True,
            "selected_pen_center_xy": None,
            "selected_pen_bbox_xyxy": None,
            "selected_gripper_marker_center_xy": [210.0, 150.0],
            "pregrasp_geometry_reason": "",
        },
        locked_target_state={
            "locked_target_bbox_xyxy": None,
            "locked_target_center_xy": None,
            "locked_target_source_step": None,
            "locked_target_source_phase": "",
            "locked_target_confidence": None,
            "locked_target_active": False,
        },
        image_width=320,
        image_height=240,
        static_target=True,
    )

    assert guidance["selected_geometry_action"] == "stop"
    assert guidance["stop_reason"] == "target_lock_missing"
    assert guidance["pregrasp_geometry_valid"] is False


def test_phase24_locked_target_geometry_guidance_stops_when_marker_missing():
    guidance = so101_vlm_primitive_motion_module._apply_locked_target_geometry_guidance(
        grounding_summary={
            "pen_candidate_valid": False,
            "gripper_marker_candidate_valid": False,
            "selected_pen_center_xy": None,
            "selected_pen_bbox_xyxy": None,
            "selected_gripper_marker_center_xy": None,
            "pregrasp_geometry_reason": "",
        },
        locked_target_state={
            "locked_target_bbox_xyxy": [100, 100, 140, 140],
            "locked_target_center_xy": [120.0, 120.0],
            "locked_target_source_step": "pre_primitive_lock",
            "locked_target_source_phase": "before_pre_primitive",
            "locked_target_confidence": 0.9,
            "locked_target_active": True,
        },
        image_width=320,
        image_height=240,
        static_target=True,
    )

    assert guidance["selected_geometry_action"] == "stop"
    assert guidance["stop_reason"] == "marker_missing"
    assert guidance["geometry_uses_pre_primitive_locked_target"] is True


def test_phase24_locked_target_state_is_not_updated_in_static_target_mode():
    initial = so101_vlm_primitive_motion_module._update_locked_target_state(
        grounding_summary={
            "pen_candidate_valid": True,
            "selected_pen_bbox_xyxy": [90, 90, 120, 120],
            "selected_pen_center_xy": [105.0, 105.0],
            "vlm_pen_candidate_confidence": 0.91,
        },
        locked_target_state={},
        step_index=0,
        static_target=True,
    )

    updated = so101_vlm_primitive_motion_module._update_locked_target_state(
        grounding_summary={
            "pen_candidate_valid": True,
            "selected_pen_bbox_xyxy": [180, 180, 220, 220],
            "selected_pen_center_xy": [200.0, 200.0],
            "vlm_pen_candidate_confidence": 0.55,
        },
        locked_target_state=initial,
        step_index=2,
        static_target=True,
    )

    assert updated["locked_target_active"] is True
    assert updated["locked_target_bbox_xyxy"] == [90, 90, 120, 120]
    assert updated["locked_target_center_xy"] == [105.0, 105.0]
    assert updated["locked_target_source_step"] == 0
    assert updated["locked_target_confidence"] == 0.91


def test_phase24_sync_locked_target_fields_to_scene_observer_updates_top_level_and_nested(tmp_path):
    scene_observer_path = tmp_path / "scene_observation.json"
    scene_observer_path.write_text(
        json.dumps(
            {
                "status": "success",
                "vlm_scene_observation": {
                    "target_name": "pen",
                    "target_visible": True,
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    so101_vlm_primitive_motion_module._sync_locked_target_fields_to_scene_observer(
        scene_observer_path,
        {
            "locked_target_bbox_xyxy": [90, 90, 120, 120],
            "locked_target_center_xy": [105.0, 105.0],
            "locked_target_source_step": 0,
            "locked_target_confidence": 0.91,
            "locked_target_active": True,
            "geometry_uses_locked_target": True,
            "current_pen_visible_but_locked_target_used": False,
            "target_temporarily_occluded": True,
            "pregrasp_geometry_reason": "Selected gripper marker center is inside expanded locked target bbox.",
            "selected_geometry_action": "stop",
            "state_machine_stop_reason": "pregrasp_geometry_reached",
            "expanded_locked_target_bbox_xyxy": [10, 20, 30, 40],
            "marker_passed_target_y": False,
        },
    )

    payload = json.loads(scene_observer_path.read_text(encoding="utf-8"))
    assert payload["locked_target_active"] is True
    assert payload["locked_target_bbox_xyxy"] == [90, 90, 120, 120]
    assert payload["geometry_uses_locked_target"] is True
    assert payload["target_temporarily_occluded"] is True
    assert payload["pregrasp_geometry_reason"] == "Selected gripper marker center is inside expanded locked target bbox."
    assert payload["selected_geometry_action"] == "stop"
    assert payload["expanded_locked_target_bbox_xyxy"] == [10, 20, 30, 40]
    assert payload["vlm_scene_observation"]["locked_target_active"] is True
    assert payload["vlm_scene_observation"]["locked_target_center_xy"] == [105.0, 105.0]
    assert payload["vlm_scene_observation"]["pregrasp_geometry_reason"] == "Selected gripper marker center is inside expanded locked target bbox."


def test_phase24_pen_candidate_lock_roi_rejects_bottom_candidate():
    valid, reason = so101_vlm_primitive_motion_module._validate_pen_candidate_lock_roi(
        {
            "bbox_xyxy": [120, 910, 180, 1010],
            "center_xy": [150.0, 960.0],
        },
        image_width=1920,
        image_height=1080,
    )

    assert valid is False
    assert "too close to the image bottom" in reason


def test_phase24_locked_target_state_does_not_lock_bottom_candidate():
    locked = so101_vlm_primitive_motion_module._update_locked_target_state(
        grounding_summary={
            "pen_candidate_valid": True,
            "selected_pen_bbox_xyxy": [120, 910, 180, 1010],
            "selected_pen_center_xy": [150.0, 960.0],
            "vlm_pen_candidate_confidence": 0.93,
            "image_width": 1920,
            "image_height": 1080,
        },
        locked_target_state={},
        step_index=0,
        static_target=True,
    )

    assert locked["locked_target_active"] is False
    assert locked["locked_target_bbox_xyxy"] is None
    assert locked["locked_target_center_xy"] is None


def test_phase24_expanded_locked_target_bbox_uses_locked_target_not_current_pen():
    guidance = so101_vlm_primitive_motion_module._apply_locked_target_geometry_guidance(
        grounding_summary={
            "pen_candidate_valid": True,
            "gripper_marker_candidate_valid": True,
            "selected_pen_center_xy": [1700.0, 800.0],
            "selected_pen_bbox_xyxy": [1616, 516, 1824, 1060],
            "selected_gripper_marker_center_xy": [1220.0, 500.0],
            "pregrasp_geometry_reason": "",
        },
        locked_target_state={
            "locked_target_bbox_xyxy": [1201, 456, 1235, 520],
            "locked_target_center_xy": [1213.5, 378.5],
            "locked_target_source_step": 1,
            "locked_target_confidence": 0.93,
            "locked_target_active": True,
        },
        image_width=1920,
        image_height=1080,
        static_target=True,
    )

    assert guidance["geometry_uses_locked_target"] is True
    assert guidance["expanded_locked_target_bbox_xyxy"] == [1121, 196, 1315, 780]


def test_phase24_safety_gate_allows_blue_marked_sponge_with_locked_target():
    gate = so101_vlm_primitive_motion_module._evaluate_safety_gate(
        {
            "target_visible": True,
            "confidence": 0.9,
            "confidence_threshold": 0.6,
            "instruction_target_match": "ambiguous",
            "selected_primitive": "move_left_small",
            "normalized_target_name": "unknown",
            "target_profile_name": "blue_marked_sponge",
            "target_candidate_valid": True,
            "locked_target_active": True,
            "selected_target_bbox_xyxy": [250, 180, 310, 220],
            "selected_gripper_marker_center_xy": [360.0, 200.0],
        }
    )

    assert gate["passed"] is True
    assert "unknown_target" not in gate["reasons"]
    assert gate["unknown_target_bypassed_by_profile"] is True
    assert gate["target_name"] == "blue_marked_sponge"
    assert gate["target_identity_source"] == "target_profile"


def test_phase24_safety_gate_bypasses_instruction_target_mismatch_with_profile_locked_target_and_marker():
    gate = so101_vlm_primitive_motion_module._evaluate_safety_gate(
        {
            "target_visible": True,
            "confidence": 0.9,
            "confidence_threshold": 0.6,
            "instruction_target_match": False,
            "selected_primitive": "move_forward_tiny",
            "normalized_target_name": "unknown",
            "target_profile_name": "blue_marked_sponge",
            "target_candidate_valid": False,
            "locked_target_active": True,
            "locked_target_center_xy": [280.0, 200.0],
            "locked_target_bbox_xyxy": [250, 180, 310, 220],
            "selected_gripper_marker_center_xy": [360.0, 200.0],
        }
    )

    assert gate["passed"] is True
    assert "instruction_target_mismatch" not in gate["reasons"]
    assert gate["unknown_target_bypassed_by_profile"] is True
    assert gate["instruction_target_mismatch_bypassed_by_profile"] is True
    assert gate["target_name"] == "blue_marked_sponge"
    assert gate["target_identity_source"] == "target_profile"


def test_phase24_safety_gate_still_blocks_unknown_target_without_profile():
    gate = so101_vlm_primitive_motion_module._evaluate_safety_gate(
        {
            "target_visible": True,
            "confidence": 0.9,
            "confidence_threshold": 0.6,
            "instruction_target_match": "ambiguous",
            "selected_primitive": "move_left_small",
            "normalized_target_name": "unknown",
            "target_profile_name": "",
            "target_candidate_valid": False,
            "locked_target_active": False,
            "selected_target_bbox_xyxy": None,
            "selected_gripper_marker_center_xy": None,
        }
    )

    assert gate["passed"] is False
    assert "unknown_target" in gate["reasons"]
    assert gate["unknown_target_bypassed_by_profile"] is False


def test_phase24_vlm_primitive_reach_state_machine_live_grounding_error_blocks(tmp_path, monkeypatch):
    catalog_payload = json.loads(Path("configs/so101_lab/vlm_primitive/leader_recorded_primitives.json").read_text(encoding="utf-8"))
    catalog_payload["presets"]["move_forward_small"]["enabled"] = True
    catalog_path = tmp_path / "vlm_primitive_catalog_state_machine_error.json"
    catalog_path.write_text(json.dumps(catalog_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def fake_live_grounding(**kwargs):
        del kwargs
        return {
            "phase": "grounding_live_scene_observer",
            "grounding_phase": "live_camera_scene_observer",
            "grounding_dry_run": False,
            "instruction": "penを取って",
            "requested_target_name": "pen",
            "raw_target_name": "",
            "normalized_target_name": "",
            "target_name_match": False,
            "instruction_target_match": False,
            "instruction_target_expected": "pen",
            "target_visible": False,
            "confidence": 0.0,
            "target_location": "unknown",
            "target_grid": {"x": 0.0, "y": 0.0, "x_label": "unknown", "y_label": "unknown"},
            "max_steps": 4,
            "confidence_threshold": 0.6,
            "steps_evaluated": 0,
            "final_selected_primitive": "",
            "primitive_sequence": [],
            "target_reached_candidate": False,
            "completed": False,
            "dry_run": False,
            "executed": False,
            "image_path": "",
            "capture_path": "",
            "camera_index": 1,
            "grounding_error": "capture_failed: camera offline",
        }, tmp_path / "grounding_error.json", tmp_path / "grounding_error.md"

    class FakeRobot:
        def __init__(self):
            self.is_connected = False

        def connect(self, calibrate=False):
            del calibrate
            self.is_connected = True

        def disconnect(self):
            self.is_connected = False

        def get_observation(self):
            return {}

        def send_action(self, action):
            return dict(action)

    class FakeExecutor:
        def __init__(self, *args, **kwargs):
            del args, kwargs
            self.robot = FakeRobot()

        def ensure_connected(self):
            self.robot.connect()
            return self.robot

        def disconnect(self):
            self.robot.disconnect()

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "_load_live_grounding_summary", fake_live_grounding)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "LeRobotSOARMExecutor", FakeExecutor)

    summary, _, _ = run_so101_vlm_primitive_reach_module.run_so101_vlm_primitive_reach(
        instruction="penを取って",
        target_name="pen",
        max_steps=4,
        confidence_threshold=0.6,
        primitive_source="leader_recorded",
        leader_primitive_path=catalog_path,
        selection_mode="state_machine",
        dry_run=False,
        i_understand_this_will_move_robot=True,
        log_dir=tmp_path / "primitive_reach_state_machine_error",
    )

    assert summary["steps_executed"] == 0
    assert summary["grounding_error"] == "capture_failed: camera offline"
    assert summary["execution_block_reason"] == "capture_failed: camera offline"


def test_phase24_safety_gate_passed_allows_state_machine_selection():
    gate = so101_vlm_primitive_motion_module._evaluate_safety_gate(
        {
            "target_visible": True,
            "confidence": 0.9,
            "confidence_threshold": 0.6,
            "instruction_target_match": "ambiguous",
            "selected_primitive": "move_left_small",
            "normalized_target_name": "blue_marked_sponge",
            "target_profile_name": "blue_marked_sponge",
            "target_candidate_valid": True,
            "locked_target_active": True,
            "selected_target_bbox_xyxy": [250, 180, 310, 220],
            "selected_gripper_marker_center_xy": [360.0, 200.0],
        }
    )
    selected = so101_vlm_primitive_motion_module._select_state_machine_step(
        {
            "selected_geometry_action": "move_left_tiny",
            "pregrasp_geometry_reason": "left correction",
        },
        [],
        {"presets": {"move_left_small": {"enabled": True}}},
    )

    assert gate["passed"] is True
    assert selected["selected_primitive"] == "move_left_small"


def test_phase24_safety_gate_blocked_records_loop_break_reason(tmp_path, monkeypatch):
    catalog_payload = json.loads(Path("configs/so101_lab/vlm_primitive/leader_recorded_primitives.json").read_text(encoding="utf-8"))
    catalog_payload["presets"]["move_left_small"]["enabled"] = True
    catalog_path = tmp_path / "vlm_primitive_catalog_state_machine_block.json"
    catalog_path.write_text(json.dumps(catalog_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def fake_live_grounding(**kwargs):
        del kwargs
        return {
            "phase": "grounding_live_scene_observer",
            "grounding_phase": "live_camera_scene_observer",
            "grounding_dry_run": False,
            "instruction": "unknownを取って",
            "requested_target_name": "unknown",
            "raw_target_name": "unknown",
            "normalized_target_name": "unknown",
            "target_name_match": False,
            "instruction_target_match": "ambiguous",
            "instruction_target_expected": "unknown",
            "target_visible": True,
            "confidence": 0.9,
            "confidence_threshold": 0.6,
            "target_profile_name": "",
            "target_candidate_valid": False,
            "locked_target_active": False,
            "selected_target_bbox_xyxy": None,
            "selected_gripper_marker_center_xy": None,
            "selected_geometry_action": "move_left_tiny",
            "state_machine_stop_reason": "",
            "pregrasp_geometry_reason": "left correction",
            "camera_profile": "",
            "geometry_camera": "overhead",
            "enabled_camera_roles": ["overhead"],
        }, tmp_path / "grounding_summary_block.json", tmp_path / "grounding_summary_block.md"

    class FakeExecutor:
        def __init__(self, *args, **kwargs):
            del args, kwargs
            self.robot = object()

        def ensure_connected(self):
            return self.robot

        def disconnect(self):
            return None

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "_load_live_grounding_summary", fake_live_grounding)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "_capture_multiview_frames", lambda **kwargs: ({"camera_profile": "", "geometry_camera": "overhead", "enabled_camera_roles": ["overhead"], "camera_results": {}}, []))
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "LeRobotSOARMExecutor", FakeExecutor)

    summary, _, _ = so101_vlm_primitive_motion_module.run_so101_vlm_primitive_reach(
        instruction="unknownを取って",
        target_name="unknown",
        max_steps=1,
        confidence_threshold=0.6,
        leader_primitive_path=catalog_path,
        selection_mode="state_machine",
        dry_run=False,
        i_understand_this_will_move_robot=True,
        log_dir=tmp_path / "primitive_reach_state_machine_block",
    )

    assert summary["execution_block_reason"] == "safety_gate_blocked"
    assert summary["loop_break_reason"] == "safety_gate_blocked"


def test_phase24_live_grounding_normalizes_target_name(tmp_path, monkeypatch):
    capture_dir = tmp_path / "captures"
    grounding_dir = tmp_path / "grounding"

    def fake_capture_task_scene(args):
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        image_path = out_dir / f"{args.scene_name}.png"
        metadata_path = out_dir / f"{args.scene_name}.json"
        image = Image.new("RGB", (320, 180), color=(210, 190, 160))
        draw = ImageDraw.Draw(image)
        draw.rectangle((70, 102, 190, 122), fill=(240, 240, 240))
        draw.rectangle((150, 102, 190, 122), fill=(40, 90, 220))
        draw.rectangle((150, 50, 182, 110), fill=(255, 120, 180))
        image.save(image_path)
        metadata_path.write_text(
            json.dumps(
                {
                    "scene_name": args.scene_name,
                    "camera_index": 2,
                    "camera_role": args.camera_role,
                    "image_path": str(image_path),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return image_path, metadata_path

    def fake_scene_observer(*, task_instruction, target_name, image_path, requested_vlm_model=None, resolved_vlm_model=None):
        del task_instruction, target_name, requested_vlm_model, resolved_vlm_model
        assert image_path.endswith("step_000.png")
        return {
            "status": "success",
            "vlm_backend": "mock",
            "image": {"image_path": image_path, "image_valid": True},
            "raw_response": '{"target_name":"pen","target_visible":true,"target_location":"front center","distractors":["hand"],"confidence":0.82,"recommended_action":"approach","risk_notes":[]}',
            "vlm_scene_observation": {
                "target_name": "pen",
                "target_visible": True,
                "target_location": "front center",
                "distractors": ["hand"],
                "confidence": 0.82,
                "recommended_action": "approach",
                "risk_notes": [],
                "wrist_motor_block_visible": True,
                "wrist_motor_block_confidence": 0.88,
                "wrist_motor_relative_position": "aligned_horizontally",
                "wrist_motor_distance_band": "pregrasp_band",
                "pregrasp_ready": True,
                "stop_recommended": True,
                "reobserve_recommended": False,
                "risk": "medium",
                "wrist_motor_reason": "The wrist motor block has reached the white box approach band.",
                "wrist_motor_over_target_band": True,
                "wrist_motor_centered_on_target_band": True,
                "wrist_motor_before_target_band": False,
                "wrist_motor_past_target_band": False,
                "target_band_occluded_by_robot": "partial",
                "gripper_tip_relation_to_target_band": "at_band",
                "pregrasp_ready_rule_candidate": True,
                    "pregrasp_rule_reason": "The wrist motor block is over and centered on the target band.",
                },
            "target_name_predicted_raw": "pen",
            "validation": {"valid": True},
            "error_message": "",
        }

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "capture_task_scene", fake_capture_task_scene)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "run_vlm_scene_observer_with_mock", fake_scene_observer)

    summary, summary_path, markdown_path = so101_vlm_primitive_motion_module._load_live_grounding_summary(
            instruction="penを取って",
            target_name="pen",
        max_steps=5,
        confidence_threshold=0.6,
        grounding_log_dir=grounding_dir,
        capture_dir=capture_dir,
        step_index=0,
        camera_role="overhead",
        camera_config="results/camera_config.json",
        camera_index=None,
        vlm_backend="mock",
        vlm_config_path="configs/so101_lab/vlm/scene_observer_v1.json",
        ollama_endpoint=None,
        vlm_model=None,
        scene_observer_image_mode="original",
    )

    assert summary_path.exists()
    assert markdown_path.exists()
    assert summary["scene_observer_image_mode"] == "original"
    assert summary["raw_target_name"] == "pen"
    assert summary["normalized_target_name"] == "pen"
    assert summary["requested_target_name"] == "pen"
    assert summary["target_name_match"] is True
    assert summary["instruction_target_match"] is True
    assert summary["camera_index"] == 2
    assert summary["original_image_path"].endswith("step_000.png")
    assert summary["detection_debug_image_path"].endswith("step_000_detection_debug.png")
    assert summary["annotated_image_path"].endswith("step_000_detection_debug.png")
    assert summary["vlm_candidate_image_path"].endswith("step_000_candidate_image.png")
    assert summary["relation_crop_path"].endswith("step_000_pen_gripper_crop.png")
    assert Path(summary["detection_debug_image_path"]).exists()
    assert Path(summary["vlm_candidate_image_path"]).exists()
    assert Path(summary["relation_crop_path"]).exists()
    assert summary["image_path"].endswith("step_000.png")
    assert summary["cv_pen_candidates"]
    assert summary["cv_gripper_marker_candidates"]
    assert summary["num_pen_blue_mask_pixels"] > 0
    assert summary["num_pen_contours_raw"] >= 1
    assert isinstance(summary["rejected_pen_candidates"], list)
    assert summary["num_marker_mask_pixels"] > 0
    assert summary["num_marker_contours_raw"] >= 1
    assert summary["num_marker_candidates_before_size_filter"] >= 1
    assert summary["num_marker_candidates_before_roi"] >= 1
    assert summary["num_marker_candidates_after_roi"] >= 1
    assert isinstance(summary["rejected_gripper_marker_candidates"], list)
    assert summary["vlm_selected_pen_candidate_id"] is not None
    assert summary["vlm_selected_gripper_marker_candidate_id"] is not None
    assert summary["vlm_candidate_selection_confidence"] >= 0.0
    assert summary["vlm_candidate_selection_reason"]
    assert summary["vlm_pen_candidate_confidence"] >= 0.0
    assert summary["vlm_pen_candidate_reason"]
    assert summary["vlm_gripper_marker_candidate_confidence"] >= 0.0
    assert summary["vlm_gripper_marker_candidate_reason"]
    assert summary["pen_candidate_valid"] is True
    assert summary["gripper_marker_candidate_valid"] is True
    assert len(summary["selected_pen_center_xy"]) == 2
    assert len(summary["selected_pen_bbox_xyxy"]) == 4
    assert len(summary["selected_gripper_marker_center_xy"]) == 2
    assert len(summary["selected_gripper_marker_bbox_xyxy"]) == 4
    assert isinstance(summary["selected_marker_distance_px"], float)
    assert summary["target_candidate_visible_cv"] is True
    assert len(summary["target_candidate_center_xy"]) == 2
    assert len(summary["target_candidate_bbox_xyxy"]) == 4
    assert summary["target_candidate_angle_deg"] in {0.0, 90.0}
    assert summary["target_candidate_detection_reason"]
    assert summary["pen_visible_cv"] is True
    assert summary["pen_detection_reason"]
    assert summary["gripper_marker_visible_cv"] is True
    assert summary["gripper_marker_visible"] is True
    assert summary["gripper_marker_detection_reason"]
    assert len(summary["pen_center_xy"]) == 2
    assert len(summary["gripper_marker_center_xy"]) == 2
    assert len(summary["pen_bbox_xyxy"]) == 4
    assert len(summary["gripper_marker_bbox_xyxy"]) == 4
    assert summary["pen_angle_deg"] in {0.0, 90.0}
    assert summary["pen_extent_estimation_reason"]
    assert summary["estimated_pen_bbox_xyxy"] is None
    assert isinstance(summary["pen_gripper_distance_px"], float)
    assert summary["gripper_marker_relative_to_pen"] in {
        "left_of_pen",
        "aligned_horizontally",
        "right_of_pen",
        "past_pen",
        "unknown",
    }
    assert isinstance(summary["pregrasp_geometry_candidate"], bool)
    assert summary["pregrasp_geometry_reason"]
    assert summary["wrist_motor_block_visible"] is True
    assert summary["wrist_motor_block_confidence"] == 0.88
    assert summary["wrist_motor_relative_position"] == "aligned_horizontally"
    assert summary["wrist_motor_distance_band"] == "pregrasp_band"
    assert summary["pregrasp_ready"] is True
    assert summary["stop_recommended"] is True
    assert summary["risk"] == "medium"
    assert summary["wrist_motor_over_target_band"] is True
    assert summary["wrist_motor_centered_on_target_band"] is True
    assert summary["wrist_motor_before_target_band"] is False
    assert summary["wrist_motor_past_target_band"] is False
    assert summary["target_band_occluded_by_robot"] == "partial"
    assert summary["gripper_tip_relation_to_target_band"] == "at_band"
    assert summary["pregrasp_ready_rule_candidate"] is True
    assert summary["pregrasp_rule_reason"] == "The wrist motor block is over and centered on the target band."
    scene_payload = json.loads((grounding_dir / "step_000_scene_observation.json").read_text(encoding="utf-8"))
    assert scene_payload["scene_observer_image_mode"] == "original"
    assert scene_payload["original_image_path"].endswith("step_000.png")
    assert scene_payload["detection_debug_image_path"].endswith("step_000_detection_debug.png")
    assert scene_payload["annotated_image_path"].endswith("step_000_detection_debug.png")
    assert scene_payload["vlm_candidate_image_path"].endswith("step_000_candidate_image.png")
    assert scene_payload["relation_crop_path"].endswith("step_000_pen_gripper_crop.png")
    assert scene_payload["cv_pen_candidates"]
    assert scene_payload["cv_gripper_marker_candidates"]
    assert scene_payload["num_pen_blue_mask_pixels"] > 0
    assert scene_payload["num_marker_mask_pixels"] > 0
    assert scene_payload["vlm_selected_pen_candidate_id"] is not None
    assert scene_payload["vlm_selected_gripper_marker_candidate_id"] is not None
    assert len(scene_payload["selected_pen_bbox_xyxy"]) == 4
    assert len(scene_payload["selected_gripper_marker_bbox_xyxy"]) == 4
    assert scene_payload["target_candidate_visible_cv"] is True
    assert scene_payload["pen_visible_cv"] is True
    assert scene_payload["gripper_marker_visible_cv"] is True
    assert scene_payload["gripper_marker_visible"] is True
    assert len(scene_payload["pen_bbox_xyxy"]) == 4
    assert len(scene_payload["gripper_marker_bbox_xyxy"]) == 4
    assert scene_payload["estimated_pen_bbox_xyxy"] is None
    assert scene_payload["vlm_scene_observation"]["target_candidate_visible_cv"] is True
    assert scene_payload["vlm_scene_observation"]["pen_visible_cv"] is True
    assert scene_payload["vlm_scene_observation"]["gripper_marker_visible_cv"] is True
    assert scene_payload["vlm_scene_observation"]["gripper_marker_visible"] is True
    assert scene_payload["vlm_scene_observation"]["vlm_selected_pen_candidate_id"] is not None
    assert scene_payload["vlm_scene_observation"]["pregrasp_geometry_candidate"] in {True, False}


def test_phase24_candidate_selection_low_confidence_disables_geometry(tmp_path, monkeypatch):
    capture_dir = tmp_path / "captures"
    grounding_dir = tmp_path / "grounding"

    def fake_capture_task_scene(args):
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        image_path = out_dir / f"{args.scene_name}.png"
        metadata_path = out_dir / f"{args.scene_name}.json"
        image = Image.new("RGB", (320, 180), color=(210, 190, 160))
        draw = ImageDraw.Draw(image)
        draw.rectangle((70, 102, 190, 122), fill=(240, 240, 240))
        draw.rectangle((150, 102, 190, 122), fill=(40, 90, 220))
        draw.rectangle((150, 50, 182, 110), fill=(255, 120, 180))
        image.save(image_path)
        metadata_path.write_text(
            json.dumps({"scene_name": args.scene_name, "camera_index": 2, "camera_role": args.camera_role, "image_path": str(image_path)}),
            encoding="utf-8",
        )
        return image_path, metadata_path

    def fake_scene_observer(**kwargs):
        del kwargs
        return {
            "status": "success",
            "vlm_backend": "mock",
            "image": {"image_valid": True},
            "raw_response": '{"target_name":"pen","target_visible":true,"target_location":"front center","distractors":[],"confidence":0.82,"recommended_action":"approach","risk_notes":[]}',
            "vlm_scene_observation": {
                "target_name": "pen",
                "target_visible": True,
                "target_location": "front center",
                "distractors": [],
                "confidence": 0.82,
                "recommended_action": "approach",
                "risk_notes": [],
            },
            "validation": {"valid": True},
            "error_message": "",
        }

    def fake_candidate_selector(**kwargs):
        del kwargs
        return {
            "status": "success",
            "selection": {
                "pen_candidate_id": "pen_candidate_01",
                "pen_confidence": 0.1,
                "pen_reason": "low confidence pen selection",
                "gripper_marker_candidate_id": "gripper_marker_candidate_01",
                "gripper_marker_confidence": 0.1,
                "gripper_marker_reason": "low confidence gripper selection",
            },
            "validation": {"valid": True},
            "error_message": "",
        }

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "capture_task_scene", fake_capture_task_scene)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "run_vlm_scene_observer_with_mock", fake_scene_observer)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "run_vlm_candidate_selector_with_mock", fake_candidate_selector)

    summary, _, _ = so101_vlm_primitive_motion_module._load_live_grounding_summary(
        instruction="penを取って",
        target_name="pen",
        max_steps=5,
        confidence_threshold=0.6,
        grounding_log_dir=grounding_dir,
        capture_dir=capture_dir,
        step_index=0,
        camera_role="overhead",
        camera_config="results/camera_config.json",
        camera_index=None,
        vlm_backend="mock",
        vlm_config_path="configs/so101_lab/vlm/scene_observer_v1.json",
        ollama_endpoint=None,
        vlm_model=None,
        scene_observer_image_mode="original",
    )

    assert summary["vlm_candidate_selection_confidence"] == 0.1
    assert summary["pen_visible_cv"] is False
    assert summary["gripper_marker_visible"] is False
    assert summary["pregrasp_geometry_candidate"] is False
    assert summary["estimated_pen_bbox_xyxy"] is None
    assert summary["vlm_selected_pen_candidate_id"] == "pen_candidate_01"
    assert summary["pen_candidate_valid"] is False
    assert summary["gripper_marker_candidate_valid"] is False


def test_phase24_candidate_selection_allows_gripper_without_pen(tmp_path, monkeypatch):
    capture_dir = tmp_path / "captures"
    grounding_dir = tmp_path / "grounding"

    def fake_capture_task_scene(args):
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        image_path = out_dir / f"{args.scene_name}.png"
        metadata_path = out_dir / f"{args.scene_name}.json"
        image = Image.new("RGB", (320, 180), color=(210, 190, 160))
        draw = ImageDraw.Draw(image)
        draw.rectangle((100, 108, 200, 122), fill=(240, 240, 240))
        draw.rectangle((165, 108, 200, 122), fill=(40, 90, 220))
        draw.rectangle((180, 60, 210, 120), fill=(255, 120, 180))
        image.save(image_path)
        metadata_path.write_text(
            json.dumps({"scene_name": args.scene_name, "camera_index": 2, "camera_role": args.camera_role, "image_path": str(image_path)}),
            encoding="utf-8",
        )
        return image_path, metadata_path

    def fake_scene_observer(**kwargs):
        del kwargs
        return {
            "status": "success",
            "vlm_backend": "mock",
            "image": {"image_valid": True},
            "raw_response": '{"target_name":"pen","target_visible":true,"target_location":"front center","distractors":[],"confidence":0.82,"recommended_action":"approach","risk_notes":[]}',
            "vlm_scene_observation": {
                "target_name": "pen",
                "target_visible": True,
                "target_location": "front center",
                "distractors": [],
                "confidence": 0.82,
                "recommended_action": "approach",
                "risk_notes": [],
            },
            "validation": {"valid": True},
            "error_message": "",
        }

    def fake_candidate_selector(**kwargs):
        del kwargs
        return {
            "status": "success",
            "selection": {
                "pen_candidate_id": "pen_candidate_01",
                "pen_confidence": 0.2,
                "pen_reason": "pen candidate is ambiguous",
                "gripper_marker_candidate_id": "gripper_marker_candidate_01",
                "gripper_marker_confidence": 0.9,
                "gripper_marker_reason": "marker is clearly on the robot wrist area",
            },
            "validation": {"valid": True},
            "error_message": "",
        }

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "capture_task_scene", fake_capture_task_scene)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "run_vlm_scene_observer_with_mock", fake_scene_observer)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "run_vlm_candidate_selector_with_mock", fake_candidate_selector)

    summary, _, _ = so101_vlm_primitive_motion_module._load_live_grounding_summary(
        instruction="penを取って",
        target_name="pen",
        max_steps=5,
        confidence_threshold=0.6,
        grounding_log_dir=grounding_dir,
        capture_dir=capture_dir,
        step_index=0,
        camera_role="overhead",
        camera_config="results/camera_config.json",
        camera_index=None,
        vlm_backend="mock",
        vlm_config_path="configs/so101_lab/vlm/scene_observer_v1.json",
        ollama_endpoint=None,
        vlm_model=None,
        scene_observer_image_mode="original",
    )

    assert summary["pen_visible_cv"] is False
    assert summary["pen_candidate_valid"] is False
    assert summary["vlm_pen_candidate_confidence"] == 0.2
    assert summary["gripper_marker_visible"] is True
    assert summary["gripper_marker_candidate_valid"] is True
    assert summary["vlm_gripper_marker_candidate_confidence"] == 0.9
    assert summary["selected_gripper_marker_center_xy"] is not None
    assert summary["selected_gripper_marker_bbox_xyxy"] is not None
    assert summary["pregrasp_geometry_candidate"] is False


def test_phase24_init_only_skips_vlm_after_locked_target(tmp_path, monkeypatch):
    capture_dir = tmp_path / "captures"
    grounding_dir = tmp_path / "grounding"
    selector_calls = {"count": 0}

    def fake_capture_task_scene(args):
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        image_path = out_dir / f"{args.scene_name}.png"
        metadata_path = out_dir / f"{args.scene_name}.json"
        image = Image.new("RGB", (320, 180), color=(210, 190, 160))
        draw = ImageDraw.Draw(image)
        draw.rectangle((70, 102, 190, 122), fill=(240, 240, 240))
        draw.rectangle((150, 102, 190, 122), fill=(40, 90, 220))
        draw.rectangle((150, 50, 182, 110), fill=(255, 120, 180))
        image.save(image_path)
        metadata_path.write_text(
            json.dumps({"scene_name": args.scene_name, "camera_index": 2, "camera_role": args.camera_role, "image_path": str(image_path)}),
            encoding="utf-8",
        )
        return image_path, metadata_path

    def fake_scene_observer(**kwargs):
        del kwargs
        return {
            "status": "success",
            "vlm_backend": "mock",
            "image": {"image_valid": True},
            "raw_response": '{"target_name":"pen","target_visible":true,"target_location":"front center","distractors":[],"confidence":0.82,"recommended_action":"approach","risk_notes":[]}',
            "vlm_scene_observation": {"target_name": "pen", "target_visible": True, "target_location": "front center", "distractors": [], "confidence": 0.82, "recommended_action": "approach", "risk_notes": []},
            "validation": {"valid": True},
            "error_message": "",
        }

    def fail_candidate_selector(**kwargs):
        del kwargs
        selector_calls["count"] += 1
        raise AssertionError("VLM candidate selector should not be called in init_only after lock")

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "capture_task_scene", fake_capture_task_scene)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "run_vlm_scene_observer_with_mock", fake_scene_observer)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "run_vlm_candidate_selector_with_mock", fail_candidate_selector)

    summary, _, _ = so101_vlm_primitive_motion_module._load_live_grounding_summary(
        instruction="penを取って",
        target_name="pen",
        max_steps=5,
        confidence_threshold=0.6,
        grounding_log_dir=grounding_dir,
        capture_dir=capture_dir,
        step_index=1,
        camera_role="overhead",
        camera_config="results/camera_config.json",
        camera_index=2,
        vlm_backend="mock",
        vlm_config_path="configs/so101_lab/vlm/scene_observer_v1.json",
        ollama_endpoint=None,
        vlm_model=None,
        vlm_selection_frequency="init_only",
        locked_target_state={
            "locked_target_bbox_xyxy": [100, 100, 200, 120],
            "locked_target_center_xy": [150, 110],
            "locked_target_active": True,
        },
        marker_tracking_state={"previous_marker_center_xy": [166, 80], "marker_lost_count": 0},
        scene_observer_image_mode="original",
    )

    assert selector_calls["count"] == 0
    assert summary["vlm_called_this_step"] is False
    assert summary["vlm_call_reason"] == "locked_target_active"
    assert summary["target_selection_source"] == "locked_target"


def test_phase24_init_only_locked_target_does_not_call_ollama_or_http(tmp_path, monkeypatch):
    capture_dir = tmp_path / "captures"
    grounding_dir = tmp_path / "grounding"

    def fake_capture_task_scene(args):
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        image_path = out_dir / f"{args.scene_name}.png"
        metadata_path = out_dir / f"{args.scene_name}.json"
        image = Image.new("RGB", (640, 480), color=(210, 190, 160))
        draw = ImageDraw.Draw(image)
        draw.rectangle((250, 180, 310, 220), fill=(240, 240, 240))
        draw.rectangle((255, 180, 310, 220), fill=(40, 90, 220))
        draw.rectangle((360, 160, 390, 230), fill=(255, 120, 180))
        image.save(image_path)
        metadata_path.write_text(json.dumps({"scene_name": args.scene_name, "camera_index": 2, "camera_role": args.camera_role}), encoding="utf-8")
        return image_path, metadata_path

    def fail_scene_observer(**kwargs):
        del kwargs
        raise AssertionError("Ollama scene observer should not be called after init_only lock")

    def fail_candidate_selector(**kwargs):
        del kwargs
        raise AssertionError("Ollama candidate selector should not be called after init_only lock")

    def fail_http(*args, **kwargs):
        del args, kwargs
        raise AssertionError("Ollama client.chat should not be called when vlm_called_this_step is false")

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "capture_task_scene", fake_capture_task_scene)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "run_vlm_scene_observer_with_ollama", fail_scene_observer)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "run_vlm_candidate_selector_with_ollama", fail_candidate_selector)
    monkeypatch.setattr(OllamaVLMClient, "chat", fail_http, raising=True)

    summary, _, _ = so101_vlm_primitive_motion_module._load_live_grounding_summary(
        instruction="spongeを取って",
        target_name="sponge",
        max_steps=5,
        confidence_threshold=0.6,
        grounding_log_dir=grounding_dir,
        capture_dir=capture_dir,
        step_index=3,
        camera_role="overhead",
        camera_config="results/camera_config.json",
        camera_index=2,
        vlm_backend="ollama",
        vlm_config_path="configs/so101_lab/vlm/scene_observer_v1.json",
        ollama_endpoint="http://localhost:11434/api/chat",
        vlm_model="llava",
        vlm_selection_frequency="init_only",
        locked_target_state={
            "locked_target_bbox_xyxy": [250, 180, 310, 220],
            "locked_target_center_xy": [280, 200],
            "locked_target_active": True,
        },
        marker_tracking_state={"previous_marker_center_xy": [375, 195], "marker_lost_count": 0},
        scene_observer_image_mode="original",
        target_profile_name="blue_marked_sponge",
    )

    assert summary["vlm_called_this_step"] is False
    assert summary["marker_selection_source"] in {"opencv_tracking", "opencv_single_candidate"}


def test_phase24_center_stop_box_is_computed_from_stop_thresholds(tmp_path):
    image_path = tmp_path / "debug.png"
    Image.new("RGB", (200, 200), color=(255, 255, 255)).save(image_path)

    so101_vlm_primitive_motion_module._annotate_selected_geometry_debug_image(
        debug_image_path=image_path,
        selected_pen_center_xy=[100.0, 100.0],
        selected_pen_bbox_xyxy=[90, 90, 110, 110],
        selected_gripper_marker_center_xy=[110.0, 110.0],
        expanded_selected_pen_bbox_xyxy=[75, 55, 125, 145],
        expanded_locked_target_bbox_xyxy=[75, 55, 125, 145],
        locked_target_center_xy=[100.0, 100.0],
        locked_target_bbox_xyxy=[90, 90, 110, 110],
        grasp_target_bbox_xyxy=[86, 89, 98, 111],
        grasp_base_center_xy=[92.0, 100.0],
        image_center_px=[100.0, 100.0],
        grasp_target_center_xy=[92.0, 100.0],
        radial_grasp_target_correction_direction="away_from_image_center",
        selected_geometry_action="move_left_tiny",
        pregrasp_dx_px=10.0,
        pregrasp_dy_px=10.0,
        stop_dx_threshold_px=30,
        stop_dy_threshold_px=45,
        stop_reason="",
        inside_expanded_bbox=True,
        center_stop_condition_met=False,
    )

    annotated = Image.open(image_path).convert("RGB")
    assert annotated.getpixel((62, 55)) != (255, 255, 255)
    assert annotated.getpixel((122, 145)) != (255, 255, 255)
    assert annotated.getpixel((100, 100)) != (255, 255, 255)
    assert annotated.getpixel((92, 100)) != (255, 255, 255)
    assert annotated.getpixel((86, 89)) != (255, 255, 255)

def test_phase24_calls_vlm_when_locked_target_missing(tmp_path, monkeypatch):
    selector_calls = {"count": 0}

    def fake_capture_task_scene(args):
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        image_path = out_dir / f"{args.scene_name}.png"
        metadata_path = out_dir / f"{args.scene_name}.json"
        image = Image.new("RGB", (320, 180), color=(210, 190, 160))
        draw = ImageDraw.Draw(image)
        draw.rectangle((70, 102, 190, 122), fill=(240, 240, 240))
        draw.rectangle((150, 102, 190, 122), fill=(40, 90, 220))
        draw.rectangle((150, 50, 182, 110), fill=(255, 120, 180))
        image.save(image_path)
        metadata_path.write_text(json.dumps({"scene_name": args.scene_name, "camera_index": 2, "camera_role": args.camera_role}), encoding="utf-8")
        return image_path, metadata_path

    def fake_scene_observer(**kwargs):
        del kwargs
        return {
            "status": "success",
            "vlm_backend": "mock",
            "image": {"image_valid": True},
            "raw_response": '{"target_name":"pen","target_visible":true,"target_location":"front center","distractors":[],"confidence":0.82,"recommended_action":"approach","risk_notes":[]}',
            "vlm_scene_observation": {"target_name": "pen", "target_visible": True, "target_location": "front center", "distractors": [], "confidence": 0.82, "recommended_action": "approach", "risk_notes": []},
            "validation": {"valid": True},
            "error_message": "",
        }

    def fake_candidate_selector(**kwargs):
        del kwargs
        selector_calls["count"] += 1
        return {
            "status": "success",
            "selection": {
                "pen_candidate_id": "pen_candidate_01",
                "pen_confidence": 0.9,
                "pen_reason": "initial lock",
                "gripper_marker_candidate_id": "gripper_marker_candidate_01",
                "gripper_marker_confidence": 0.9,
                "gripper_marker_reason": "initial marker",
            },
            "validation": {"valid": True},
            "error_message": "",
        }

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "capture_task_scene", fake_capture_task_scene)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "run_vlm_scene_observer_with_mock", fake_scene_observer)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "run_vlm_candidate_selector_with_mock", fake_candidate_selector)

    summary, _, _ = so101_vlm_primitive_motion_module._load_live_grounding_summary(
        instruction="penを取って",
        target_name="pen",
        max_steps=5,
        confidence_threshold=0.6,
        grounding_log_dir=tmp_path / "grounding",
        capture_dir=tmp_path / "captures",
        step_index=0,
        camera_role="overhead",
        camera_config="results/camera_config.json",
        camera_index=2,
        vlm_backend="mock",
        vlm_config_path="configs/so101_lab/vlm/scene_observer_v1.json",
        ollama_endpoint=None,
        vlm_model=None,
        vlm_selection_frequency="init_only",
        locked_target_state={"locked_target_active": False},
        marker_tracking_state={"previous_marker_center_xy": None, "marker_lost_count": 0},
        scene_observer_image_mode="original",
    )

    assert selector_calls["count"] == 1
    assert summary["vlm_called_this_step"] is True
    assert summary["vlm_call_reason"] == "locked_target_missing"
    assert summary["target_selection_source"] == "vlm_initial"


def test_phase24_marker_tracking_selects_nearest_candidate(tmp_path, monkeypatch):
    def fake_capture_task_scene(args):
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        image_path = out_dir / f"{args.scene_name}.png"
        metadata_path = out_dir / f"{args.scene_name}.json"
        image = Image.new("RGB", (320, 180), color=(210, 190, 160))
        draw = ImageDraw.Draw(image)
        draw.rectangle((70, 102, 190, 122), fill=(240, 240, 240))
        draw.rectangle((150, 102, 190, 122), fill=(40, 90, 220))
        draw.rectangle((150, 50, 182, 110), fill=(255, 120, 180))
        draw.rectangle((250, 55, 280, 115), fill=(255, 120, 180))
        image.save(image_path)
        metadata_path.write_text(json.dumps({"scene_name": args.scene_name, "camera_index": 2, "camera_role": args.camera_role}), encoding="utf-8")
        return image_path, metadata_path

    def fake_scene_observer(**kwargs):
        del kwargs
        return {
            "status": "success",
            "vlm_backend": "mock",
            "image": {"image_valid": True},
            "raw_response": '{"target_name":"pen","target_visible":true,"target_location":"front center","distractors":[],"confidence":0.82,"recommended_action":"approach","risk_notes":[]}',
            "vlm_scene_observation": {"target_name": "pen", "target_visible": True, "target_location": "front center", "distractors": [], "confidence": 0.82, "recommended_action": "approach", "risk_notes": []},
            "validation": {"valid": True},
            "error_message": "",
        }

    def fail_candidate_selector(**kwargs):
        del kwargs
        raise AssertionError("tracking path should not call VLM")

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "capture_task_scene", fake_capture_task_scene)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "run_vlm_scene_observer_with_mock", fake_scene_observer)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "run_vlm_candidate_selector_with_mock", fail_candidate_selector)

    summary, _, _ = so101_vlm_primitive_motion_module._load_live_grounding_summary(
        instruction="penを取って",
        target_name="pen",
        max_steps=5,
        confidence_threshold=0.6,
        grounding_log_dir=tmp_path / "grounding",
        capture_dir=tmp_path / "captures",
        step_index=1,
        camera_role="overhead",
        camera_config="results/camera_config.json",
        camera_index=2,
        vlm_backend="mock",
        vlm_config_path="configs/so101_lab/vlm/scene_observer_v1.json",
        ollama_endpoint=None,
        vlm_model=None,
        vlm_selection_frequency="init_only",
        locked_target_state={"locked_target_active": True},
        marker_tracking_state={"previous_marker_center_xy": [166, 80], "marker_lost_count": 0},
        scene_observer_image_mode="original",
    )

    assert summary["vlm_called_this_step"] is False
    assert summary["marker_selection_source"] == "opencv_tracking"
    assert summary["selected_gripper_marker_center_xy"] is not None
    assert summary["marker_tracking_distance_px"] is not None
    assert summary["marker_tracking_distance_px"] < 40


def test_phase24_on_lost_requests_vlm_reacquire_after_marker_loss(tmp_path, monkeypatch):
    selector_calls = {"count": 0}

    def fake_capture_task_scene(args):
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        image_path = out_dir / f"{args.scene_name}.png"
        metadata_path = out_dir / f"{args.scene_name}.json"
        image = Image.new("RGB", (320, 180), color=(210, 190, 160))
        draw = ImageDraw.Draw(image)
        draw.rectangle((70, 102, 190, 122), fill=(240, 240, 240))
        draw.rectangle((150, 102, 190, 122), fill=(40, 90, 220))
        image.save(image_path)
        metadata_path.write_text(json.dumps({"scene_name": args.scene_name, "camera_index": 2, "camera_role": args.camera_role}), encoding="utf-8")
        return image_path, metadata_path

    def fake_scene_observer(**kwargs):
        del kwargs
        return {
            "status": "success",
            "vlm_backend": "mock",
            "image": {"image_valid": True},
            "raw_response": '{"target_name":"pen","target_visible":true,"target_location":"front center","distractors":[],"confidence":0.82,"recommended_action":"approach","risk_notes":[]}',
            "vlm_scene_observation": {"target_name": "pen", "target_visible": True, "target_location": "front center", "distractors": [], "confidence": 0.82, "recommended_action": "approach", "risk_notes": []},
            "validation": {"valid": True},
            "error_message": "",
        }

    def fake_candidate_selector(**kwargs):
        del kwargs
        selector_calls["count"] += 1
        return {
            "status": "success",
            "selection": {
                "pen_candidate_id": "pen_candidate_01",
                "pen_confidence": 0.9,
                "pen_reason": "reacquire target",
                "gripper_marker_candidate_id": None,
                "gripper_marker_confidence": 0.0,
                "gripper_marker_reason": "marker lost",
            },
            "validation": {"valid": True},
            "error_message": "",
        }

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "capture_task_scene", fake_capture_task_scene)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "run_vlm_scene_observer_with_mock", fake_scene_observer)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "run_vlm_candidate_selector_with_mock", fake_candidate_selector)

    summary, _, _ = so101_vlm_primitive_motion_module._load_live_grounding_summary(
        instruction="penを取って",
        target_name="pen",
        max_steps=5,
        confidence_threshold=0.6,
        grounding_log_dir=tmp_path / "grounding",
        capture_dir=tmp_path / "captures",
        step_index=2,
        camera_role="overhead",
        camera_config="results/camera_config.json",
        camera_index=2,
        vlm_backend="mock",
        vlm_config_path="configs/so101_lab/vlm/scene_observer_v1.json",
        ollama_endpoint=None,
        vlm_model=None,
        vlm_selection_frequency="on_lost",
        locked_target_state={"locked_target_active": True},
        marker_tracking_state={"previous_marker_center_xy": [166, 80], "marker_lost_count": 1},
        marker_lost_reacquire_steps=2,
        scene_observer_image_mode="original",
    )

    assert selector_calls["count"] == 1
    assert summary["vlm_called_this_step"] is True
    assert summary["vlm_call_reason"] == "marker_lost_consecutive"


def test_phase24_every_step_calls_vlm_each_time(tmp_path, monkeypatch):
    selector_calls = {"count": 0}

    def fake_capture_task_scene(args):
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        image_path = out_dir / f"{args.scene_name}.png"
        metadata_path = out_dir / f"{args.scene_name}.json"
        image = Image.new("RGB", (320, 180), color=(210, 190, 160))
        draw = ImageDraw.Draw(image)
        draw.rectangle((70, 102, 190, 122), fill=(240, 240, 240))
        draw.rectangle((150, 102, 190, 122), fill=(40, 90, 220))
        draw.rectangle((150, 50, 182, 110), fill=(255, 120, 180))
        image.save(image_path)
        metadata_path.write_text(json.dumps({"scene_name": args.scene_name, "camera_index": 2, "camera_role": args.camera_role}), encoding="utf-8")
        return image_path, metadata_path

    def fake_scene_observer(**kwargs):
        del kwargs
        return {
            "status": "success",
            "vlm_backend": "mock",
            "image": {"image_valid": True},
            "raw_response": '{"target_name":"pen","target_visible":true,"target_location":"front center","distractors":[],"confidence":0.82,"recommended_action":"approach","risk_notes":[]}',
            "vlm_scene_observation": {"target_name": "pen", "target_visible": True, "target_location": "front center", "distractors": [], "confidence": 0.82, "recommended_action": "approach", "risk_notes": []},
            "validation": {"valid": True},
            "error_message": "",
        }

    def fake_candidate_selector(**kwargs):
        del kwargs
        selector_calls["count"] += 1
        return {
            "status": "success",
            "selection": {
                "pen_candidate_id": "pen_candidate_01",
                "pen_confidence": 0.9,
                "pen_reason": "always verify",
                "gripper_marker_candidate_id": "gripper_marker_candidate_01",
                "gripper_marker_confidence": 0.9,
                "gripper_marker_reason": "always verify marker",
            },
            "validation": {"valid": True},
            "error_message": "",
        }

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "capture_task_scene", fake_capture_task_scene)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "run_vlm_scene_observer_with_mock", fake_scene_observer)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "run_vlm_candidate_selector_with_mock", fake_candidate_selector)

    for step_index in (0, 1):
        summary, _, _ = so101_vlm_primitive_motion_module._load_live_grounding_summary(
            instruction="penを取って",
            target_name="pen",
            max_steps=5,
            confidence_threshold=0.6,
            grounding_log_dir=tmp_path / f"grounding_{step_index}",
            capture_dir=tmp_path / f"captures_{step_index}",
            step_index=step_index,
            camera_role="overhead",
            camera_config="results/camera_config.json",
            camera_index=2,
            vlm_backend="mock",
            vlm_config_path="configs/so101_lab/vlm/scene_observer_v1.json",
            ollama_endpoint=None,
            vlm_model=None,
            vlm_selection_frequency="every_step",
            locked_target_state={"locked_target_active": True},
            marker_tracking_state={"previous_marker_center_xy": [166, 80], "marker_lost_count": 0},
            scene_observer_image_mode="original",
        )
        assert summary["vlm_called_this_step"] is True
        assert summary["vlm_call_reason"] == "every_step"

    assert selector_calls["count"] == 2


def test_phase24_target_aliases_and_legacy_pen_candidate_id_are_both_supported(tmp_path, monkeypatch):
    capture_dir = tmp_path / "captures"
    grounding_dir = tmp_path / "grounding"

    def fake_capture_task_scene(args):
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        image_path = out_dir / f"{args.scene_name}.png"
        metadata_path = out_dir / f"{args.scene_name}.json"
        image = Image.new("RGB", (320, 180), color=(210, 190, 160))
        draw = ImageDraw.Draw(image)
        draw.rectangle((100, 108, 200, 122), fill=(240, 240, 240))
        draw.rectangle((165, 108, 200, 122), fill=(40, 90, 220))
        draw.rectangle((180, 60, 210, 120), fill=(255, 120, 180))
        image.save(image_path)
        metadata_path.write_text(
            json.dumps({"scene_name": args.scene_name, "camera_index": 2, "camera_role": args.camera_role, "image_path": str(image_path)}),
            encoding="utf-8",
        )
        return image_path, metadata_path

    def fake_scene_observer(**kwargs):
        del kwargs
        return {
            "status": "success",
            "vlm_backend": "mock",
            "image": {"image_valid": True},
            "raw_response": '{"target_name":"pen","target_visible":true,"target_location":"front center","distractors":[],"confidence":0.82,"recommended_action":"approach","risk_notes":[]}',
            "vlm_scene_observation": {
                "target_name": "pen",
                "target_visible": True,
                "target_location": "front center",
                "distractors": [],
                "confidence": 0.82,
                "recommended_action": "approach",
                "risk_notes": [],
            },
            "validation": {"valid": True},
            "error_message": "",
        }

    def fake_candidate_selector(**kwargs):
        del kwargs
        return {
            "status": "success",
            "selection": {
                "pen_candidate_id": "pen_candidate_01",
                "pen_confidence": 0.95,
                "pen_reason": "legacy pen key path",
                "gripper_marker_candidate_id": "gripper_marker_candidate_01",
                "gripper_marker_confidence": 0.91,
                "gripper_marker_reason": "marker is clear",
            },
            "validation": {"valid": True},
            "error_message": "",
        }

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "capture_task_scene", fake_capture_task_scene)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "run_vlm_scene_observer_with_mock", fake_scene_observer)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "run_vlm_candidate_selector_with_mock", fake_candidate_selector)

    summary, _, _ = so101_vlm_primitive_motion_module._load_live_grounding_summary(
        instruction="pick up the sponge block",
        target_name="pen",
        max_steps=5,
        confidence_threshold=0.6,
        grounding_log_dir=grounding_dir,
        capture_dir=capture_dir,
        step_index=0,
        camera_role="overhead",
        camera_config="results/camera_config.json",
        camera_index=None,
        vlm_backend="mock",
        vlm_config_path="configs/so101_lab/vlm/scene_observer_v1.json",
        ollama_endpoint=None,
        vlm_model=None,
        scene_observer_image_mode="original",
        target_profile_name="blue_whiteboard_pen",
    )

    assert summary["vlm_selected_pen_candidate_id"] == "pen_candidate_01"
    assert summary["vlm_selected_target_candidate_id"] == "pen_candidate_01"
    assert summary["target_candidate_valid"] is True
    assert summary["selected_target_bbox_xyxy"] == summary["selected_pen_bbox_xyxy"]
    assert summary["selected_target_center_xy"] == summary["selected_pen_center_xy"]
    assert summary["target_profile_name"] == "blue_whiteboard_pen"


def test_phase24_gripper_marker_accepts_vertical_robot_tape(tmp_path):
    image_path = tmp_path / "vertical_marker_accept.png"
    image = Image.new("RGB", (320, 180), color=(210, 190, 160))
    draw = ImageDraw.Draw(image)
    draw.rectangle((70, 102, 190, 122), fill=(240, 240, 240))
    draw.rectangle((150, 102, 190, 122), fill=(40, 90, 220))
    draw.rectangle((220, 48, 255, 140), fill=(255, 120, 180))
    image.save(image_path)

    geometry = so101_vlm_primitive_motion_module._detect_pen_and_gripper_marker_geometry_from_image(image_path)

    assert geometry["cv_pen_candidates"]
    assert geometry["cv_gripper_marker_candidates"]
    marker = geometry["cv_gripper_marker_candidates"][0]
    width = marker["bbox_xyxy"][2] - marker["bbox_xyxy"][0]
    height = marker["bbox_xyxy"][3] - marker["bbox_xyxy"][1]
    assert 15 <= width <= 120
    assert 30 <= height <= 180


def test_phase24_blue_supported_pen_candidate_relaxes_aspect_ratio():
    valid, reason = so101_vlm_primitive_motion_module._validate_pen_candidate_roi(
        {
            "bbox_xyxy": [80, 90, 130, 118],
            "aspect_ratio": 1.8,
            "blue_support": True,
        },
        image_width=320,
        image_height=180,
    )

    assert valid is True
    assert "passed ROI validation" in reason


def test_phase24_pen_candidate_without_blue_support_still_needs_strong_elongation():
    valid, reason = so101_vlm_primitive_motion_module._validate_pen_candidate_roi(
        {
            "bbox_xyxy": [80, 90, 130, 118],
            "aspect_ratio": 1.6,
            "blue_support": False,
        },
        image_width=320,
        image_height=180,
    )

    assert valid is False
    assert "not elongated enough" in reason


def test_phase24_target_profile_blue_marked_sponge_accepts_low_aspect_ratio_with_blue_support():
    target_profile = so101_vlm_primitive_motion_module._resolve_target_profile("blue_marked_sponge")
    valid, reason = so101_vlm_primitive_motion_module._validate_pen_candidate_roi(
        {
            "bbox_xyxy": [80, 90, 132, 122],
            "aspect_ratio": 1.625,
            "blue_support": True,
        },
        image_width=320,
        image_height=180,
        target_profile=target_profile,
    )

    assert valid is True
    assert "passed ROI validation" in reason


def test_phase24_target_profile_blue_whiteboard_pen_keeps_elongated_requirement():
    target_profile = so101_vlm_primitive_motion_module._resolve_target_profile("blue_whiteboard_pen")
    valid, reason = so101_vlm_primitive_motion_module._validate_pen_candidate_roi(
        {
            "bbox_xyxy": [80, 90, 132, 122],
            "aspect_ratio": 1.625,
            "blue_support": True,
        },
        image_width=320,
        image_height=180,
        target_profile=target_profile,
    )

    assert valid is False
    assert "not elongated enough" in reason


def test_phase24_target_profiles_define_different_overlap_margins():
    pen_profile = so101_vlm_primitive_motion_module._resolve_target_profile("blue_whiteboard_pen")
    sponge_profile = so101_vlm_primitive_motion_module._resolve_target_profile("blue_marked_sponge")

    assert pen_profile["overlap_margin_x_px"] == 80
    assert pen_profile["overlap_margin_y_px"] == 260
    assert sponge_profile["overlap_margin_x_px"] == 25
    assert sponge_profile["overlap_margin_y_px"] == 45
    assert sponge_profile["stop_dx_threshold_px"] == 30
    assert sponge_profile["stop_dy_threshold_px"] == 45


def test_phase24_target_profile_catalog_exists_and_contains_sponge_profile():
    config_path = Path("configs/so101_lab/vlm_primitive/target_profiles.json")
    assert config_path.exists()
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    assert "profiles" in payload
    assert "blue_marked_sponge" in payload["profiles"]
    assert payload["profiles"]["blue_marked_sponge"]["target_label"] == "blue marked sponge"


def test_phase24_resolve_target_profile_accepts_override_for_auto():
    profile = so101_vlm_primitive_motion_module._resolve_target_profile(
        "auto",
        profile_override={
            "profile_name": "auto",
            "target_label": "custom auto target",
            "shape_mode": "blob_or_rect",
            "min_area_px": 123,
            "max_area_px": 4567,
        },
    )

    assert profile["profile_name"] == "auto"
    assert profile["target_label"] == "custom auto target"
    assert profile["shape_mode"] == "blob_or_rect"
    assert profile["min_area_px"] == 123
    assert profile["max_area_px"] == 4567
    assert "lock_roi" in profile


def test_phase24_compute_auto_target_profile_from_candidate_generates_profile(tmp_path):
    image_path = tmp_path / "auto_target_input.png"
    image = Image.new("RGB", (640, 480), color=(30, 30, 30))
    draw = ImageDraw.Draw(image)
    draw.rectangle((220, 150, 340, 260), fill=(40, 90, 220))
    image.save(image_path)

    generated = so101_vlm_primitive_motion_module._compute_auto_target_profile_from_candidate(
        image_path=image_path,
        selected_candidate={
            "candidate_id": "target_candidate_01",
            "bbox_xyxy": [220, 150, 340, 260],
            "center_xy": [280.0, 205.0],
        },
        target_name="blue marked sponge",
        detector_mode="auto",
        bootstrap_confidence=0.87,
    )

    assert generated["selected_detector_mode"] in {"color_blob", "rect_blob", "thin_rect"}
    assert generated["vlm_bootstrap_bbox_xyxy"] == [220, 150, 340, 260]
    assert generated["target_profile"]["profile_name"] == "auto"
    assert generated["target_profile"]["target_label"] == "blue marked sponge"
    assert generated["auto_hsv_ranges"]
    assert generated["auto_area_range_px"][0] < generated["auto_area_range_px"][1]
    assert generated["auto_profile_confidence"] > 0.6
    assert generated["auto_target_expanded_bbox_xyxy"][0] < 220
    assert generated["auto_color_consistency"] is True


def test_phase24_validate_auto_bootstrap_bbox_rejects_small_region():
    result = so101_vlm_primitive_motion_module._validate_auto_bootstrap_bbox(
        [259, 162, 294, 180],
        image_width=640,
        image_height=480,
        min_width_px=40.0,
        min_height_px=30.0,
        min_area_px=1800.0,
        max_area_ratio=0.35,
    )

    assert result["valid"] is False
    assert "bootstrap_bbox_too_narrow" in result["reject_reasons"]
    assert "bootstrap_bbox_too_short" in result["reject_reasons"]
    assert "bootstrap_bbox_too_small" in result["reject_reasons"]


def test_phase24_auto_color_quality_flags_blue_name_mismatch():
    crop = np.zeros((40, 40, 3), dtype=np.uint8)
    crop[..., 0] = 25
    crop[..., 1] = 200
    crop[..., 2] = 200

    quality = so101_vlm_primitive_motion_module._compute_auto_color_quality(
        crop_hsv=crop,
        dominant_color="yellow",
        target_name="blue marked sponge",
    )

    assert quality["auto_color_consistency"] is False
    assert "dominant_color_mismatch" in quality["auto_profile_reject_reasons"]


def test_phase24_generic_object_proposals_detect_colored_blob(tmp_path):
    image_path = tmp_path / "generic_proposals.png"
    image = Image.new("RGB", (640, 480), color=(180, 170, 150))
    draw = ImageDraw.Draw(image)
    draw.rectangle((250, 180, 380, 280), fill=(30, 90, 230))
    image.save(image_path)

    proposals, rejected = so101_vlm_primitive_motion_module._generate_generic_object_proposals(image_path)

    assert proposals
    assert proposals[0]["candidate_id"].startswith("generic_object_")
    assert proposals[0]["candidate_source"] == "generic_object_proposals"
    assert isinstance(rejected, list)


def test_phase24_refine_object_bbox_from_seed_expands_small_seed(tmp_path):
    image_path = tmp_path / "seed_refine.png"
    image = Image.new("RGB", (640, 480), color=(180, 170, 150))
    draw = ImageDraw.Draw(image)
    draw.rectangle((220, 150, 360, 300), fill=(30, 90, 230))
    draw.rectangle((270, 190, 300, 215), fill=(20, 60, 200))
    image.save(image_path)

    refined = so101_vlm_primitive_motion_module._refine_object_bbox_from_seed(
        image_path,
        seed_bbox_xyxy=[270, 190, 300, 215],
        expand_scale=4.0,
        expand_min_px=100,
        refine_mode="auto",
    )

    assert refined["object_bbox_xyxy"] is not None
    assert refined["object_bbox_xyxy"][0] <= 270
    assert refined["object_bbox_xyxy"][2] >= 300


def test_phase24_run_reach_auto_target_profile_stops_when_generation_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(
        so101_vlm_primitive_motion_module,
        "_generate_auto_target_profile",
        lambda **kwargs: {
            "success": False,
            "error": "auto_target_profile_no_cv_candidates",
            "camera_warnings": ["no candidates"],
            "capture_summary": {"top_frame_path": "", "top_frame_available": False},
            "visual_inputs": {"vlm_candidate_image_path": "", "detection_debug_image_path": ""},
        },
    )

    summary, summary_path, markdown_path = so101_vlm_primitive_motion_module.run_so101_vlm_primitive_reach(
        instruction="Grasp the blue marked sponge.",
        target_name="blue marked sponge",
        selection_mode="vector_policy",
        target_profile_name="auto",
        dry_run=True,
        max_steps=2,
        log_dir=tmp_path / "auto_profile_failure",
    )

    assert summary["auto_target_profile_enabled"] is True
    assert summary["executed"] is False
    assert summary["execution_block_reason"] == "auto_target_profile_generation_failed"
    assert summary["auto_target_profile_generation_error"] == "auto_target_profile_no_cv_candidates"
    assert summary_path.exists()
    assert markdown_path.exists()


def test_phase24_finalize_auto_target_profile_result_marks_bootstrap_no_candidate_selected():
    finalized = so101_vlm_primitive_motion_module._finalize_auto_target_profile_result(
        {
            "success": False,
            "visual_inputs": {"vlm_candidate_image_path": ""},
            "candidate_selection_result": {"raw_response": "", "parse_error": ""},
        }
    )

    assert finalized["success"] is False
    assert finalized["auto_target_profile_generation_failed"] == "bootstrap_no_candidate_selected"
    assert finalized["auto_profile_reject_reasons"] == ["bootstrap_no_candidate_selected"]
    assert finalized["auto_target_profile_path"] is None
    assert finalized["auto_profile_confidence"] == 0.0


def test_phase24_finalize_auto_target_profile_result_marks_missing_profile_file(tmp_path):
    missing_path = tmp_path / "missing_auto_target_profile.json"
    finalized = so101_vlm_primitive_motion_module._finalize_auto_target_profile_result(
        {
            "success": True,
            "auto_target_profile_path": str(missing_path),
            "selected_detector_mode": "color_blob",
            "auto_hsv_ranges": {"h": [1, 2], "s": [3, 4], "v": [5, 6]},
            "auto_profile_confidence": 0.9,
            "vlm_bootstrap_selected_candidate_id": "target_candidate_01",
            "vlm_bootstrap_bbox_xyxy": [10, 10, 80, 80],
        }
    )

    assert finalized["success"] is False
    assert finalized["auto_target_profile_generation_failed"] == "auto_profile_file_missing"
    assert finalized["auto_target_profile_path"] is None


def test_phase24_finalize_auto_target_profile_result_marks_profile_not_generated(tmp_path):
    profile_path = tmp_path / "auto_target_profile.json"
    profile_path.write_text("{}", encoding="utf-8")
    finalized = so101_vlm_primitive_motion_module._finalize_auto_target_profile_result(
        {
            "success": True,
            "auto_target_profile_path": str(profile_path),
            "selected_detector_mode": None,
            "auto_hsv_ranges": None,
            "auto_profile_confidence": None,
            "vlm_bootstrap_selected_candidate_id": "target_candidate_01",
            "vlm_bootstrap_bbox_xyxy": [10, 10, 80, 80],
        }
    )

    assert finalized["success"] is False
    assert finalized["auto_target_profile_generation_failed"] == "auto_profile_not_generated"


def test_phase24_finalize_auto_target_profile_result_allows_seed_anchor_motion_without_profile():
    finalized = so101_vlm_primitive_motion_module._finalize_auto_target_profile_result(
        {
            "success": True,
            "error": "object_profile_not_generated",
            "selected_detector_mode": "seed_anchor",
            "auto_target_anchor_valid": True,
            "auto_target_anchor_center_xy": [276.5, 171.0],
            "auto_target_seed_bbox_xyxy": [259, 162, 294, 180],
            "auto_target_profile_usable_for_motion": True,
            "auto_target_profile_usable_for_saving": False,
            "auto_profile_confidence": 0.72,
            "vlm_bootstrap_selected_candidate_id": "target_candidate_01",
            "vlm_bootstrap_bbox_xyxy": [259, 162, 294, 180],
        }
    )

    assert finalized["success"] is True
    assert finalized["auto_target_profile_generation_failed"] == "object_profile_not_generated"
    assert finalized["auto_target_profile_usable_for_motion"] is True
    assert finalized["auto_target_profile_usable_for_saving"] is False
    assert finalized["auto_target_anchor_valid"] is True
    assert finalized["auto_target_profile_path"] is None


def test_phase24_grid_cell_to_anchor_computes_expected_center():
    anchor = so101_vlm_primitive_motion_module._grid_cell_to_anchor(
        selected_cell="D3",
        rows=6,
        cols=8,
        image_width=640,
        image_height=480,
        relative_position_in_cell={"x": 0.5, "y": 0.5},
    )

    assert anchor["valid"] is True
    assert anchor["selected_cell"] == "D3"
    assert anchor["cell_bbox_xyxy"] == [240, 160, 320, 240]
    assert anchor["anchor_center_xy"] == [280.0, 200.0]


def test_phase24_grid_cell_to_anchor_rejects_invalid_cell():
    anchor = so101_vlm_primitive_motion_module._grid_cell_to_anchor(
        selected_cell="Z99",
        rows=6,
        cols=8,
        image_width=640,
        image_height=480,
    )

    assert anchor["valid"] is False
    assert anchor["error"] == "selected_cell_out_of_range"


def test_phase24_vlm_grid_anchor_grounding_computes_locked_anchor(tmp_path, monkeypatch):
    image_path = tmp_path / "vlm_grid_anchor_top.png"
    Image.new("RGB", (640, 480), color=(120, 120, 120)).save(image_path)

    def fake_capture_multiview_frames(**kwargs):
        del kwargs
        return (
            {
                "camera_profile": "test_profile",
                "geometry_camera": "top",
                "enabled_camera_roles": ["top"],
                "camera_results": {
                    "top": {
                        "role": "top",
                        "image_path": str(image_path),
                        "metadata_path": str(tmp_path / "top.json"),
                        "source_type": "opencv",
                        "available": True,
                        "frame_width": 640,
                        "frame_height": 480,
                        "mean_brightness": 120.0,
                    }
                },
            },
            [],
        )

    def fake_preflight(self):
        return True, ""

    def fake_chat(self, prompt, image_paths):
        del prompt, image_paths
        return {
            "message": {
                "content": json.dumps(
                    {
                        "target_name": "red block",
                        "selected_cell": "D3",
                        "confidence": 0.91,
                        "reason": "The red block is centered in D3.",
                        "optional_relative_position_in_cell": {"x": 0.5, "y": 0.5},
                    }
                )
            }
        }

    monkeypatch.setattr(
        so101_vlm_primitive_motion_module,
        "_capture_multiview_frames",
        fake_capture_multiview_frames,
        raising=True,
    )
    monkeypatch.setattr(OllamaVLMClient, "preflight_check", fake_preflight, raising=True)
    monkeypatch.setattr(OllamaVLMClient, "chat", fake_chat, raising=True)

    result = so101_vlm_primitive_motion_module._run_vlm_grid_anchor_grounding(
        instruction="Move to the red block.",
        target_name="red block",
        capture_dir=tmp_path,
        camera_role="overhead",
        camera_config="results/camera_config.json",
        camera_index=0,
        camera_profile=None,
        camera_profiles_path=None,
        geometry_camera="top",
        vlm_backend="ollama",
        vlm_config_path="configs/so101_lab/vlm/scene_observer_v1.json",
        ollama_endpoint="http://localhost:11434/api/chat",
        vlm_model="llava",
        rows=6,
        cols=8,
        min_confidence=0.5,
    )

    assert result["vlm_grid_anchor_valid"] is True
    assert result["vlm_grid_anchor_cell"] == "D3"
    assert result["vlm_grid_anchor_center_xy"] == [280.0, 200.0]
    assert result["vlm_grid_anchor_bbox_xyxy"] == [240, 160, 320, 240]
    assert Path(result["vlm_grid_anchor_debug_image_path"]).exists()


def test_phase24_render_vlm_grid_anchor_image_margin_labels_keeps_cells_clear(tmp_path):
    image_path = tmp_path / "grid_source.png"
    output_path = tmp_path / "grid_debug.png"
    Image.new("RGB", (640, 480), color=(30, 30, 30)).save(image_path)

    rendered = so101_vlm_primitive_motion_module._render_vlm_grid_anchor_image(
        original_image_path=image_path,
        output_path=output_path,
        rows=6,
        cols=8,
        label_style="margin",
    )

    assert rendered["grid_margin_left"] > 0
    assert rendered["grid_margin_top"] > 0
    assert rendered["grid_label_style"] == "margin"
    assert output_path.exists()


def test_phase24_vlm_coarse_to_fine_anchor_grounding_refines_anchor(tmp_path, monkeypatch):
    image_path = tmp_path / "vlm_coarse_to_fine_top.png"
    Image.new("RGB", (640, 480), color=(120, 120, 120)).save(image_path)

    def fake_capture_multiview_frames(**kwargs):
        del kwargs
        return (
            {
                "camera_profile": "test_profile",
                "geometry_camera": "top",
                "enabled_camera_roles": ["top"],
                "camera_results": {
                    "top": {
                        "role": "top",
                        "image_path": str(image_path),
                        "metadata_path": str(tmp_path / "top.json"),
                        "source_type": "opencv",
                        "available": True,
                        "frame_width": 640,
                        "frame_height": 480,
                        "mean_brightness": 120.0,
                    }
                },
            },
            [],
        )

    responses = iter(
        [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "target_name": "red block",
                            "selected_cell": "D3",
                            "confidence": 0.91,
                            "reason": "coarse",
                            "optional_relative_position_in_cell": {"x": 0.5, "y": 0.5},
                        }
                    )
                }
            },
            {
                "message": {
                    "content": json.dumps(
                        {
                            "target_name": "red block",
                            "selected_cell": "B2",
                            "confidence": 0.82,
                            "reason": "fine",
                            "optional_relative_position_in_cell": {"x": 0.5, "y": 0.5},
                        }
                    )
                }
            },
        ]
    )

    def fake_preflight(self):
        return True, ""

    def fake_chat(self, prompt, image_paths):
        del prompt, image_paths
        return next(responses)

    monkeypatch.setattr(
        so101_vlm_primitive_motion_module,
        "_capture_multiview_frames",
        fake_capture_multiview_frames,
        raising=True,
    )
    monkeypatch.setattr(OllamaVLMClient, "preflight_check", fake_preflight, raising=True)
    monkeypatch.setattr(OllamaVLMClient, "chat", fake_chat, raising=True)

    result = so101_vlm_primitive_motion_module._run_vlm_coarse_to_fine_anchor_grounding(
        instruction="Move to the red block.",
        target_name="red block",
        capture_dir=tmp_path,
        camera_role="overhead",
        camera_config="results/camera_config.json",
        camera_index=0,
        camera_profile=None,
        camera_profiles_path=None,
        geometry_camera="top",
        vlm_backend="ollama",
        vlm_config_path="configs/so101_lab/vlm/scene_observer_v1.json",
        ollama_endpoint="http://localhost:11434/api/chat",
        vlm_model="llava",
        coarse_rows=6,
        coarse_cols=8,
        fine_rows=4,
        fine_cols=4,
        fine_expand_scale=1.8,
        coarse_min_confidence=0.5,
        fine_min_confidence=0.4,
        label_style="margin",
    )

    assert result["target_grounding_failed"] is None
    assert result["vlm_coarse_anchor_cell"] == "D3"
    assert result["vlm_fine_anchor_cell"] == "B2"
    assert result["vlm_coarse_anchor_cell_bbox_xyxy"] == [240, 160, 320, 240]
    assert result["vlm_fine_anchor_context_crop_bbox_xyxy"] == [208, 128, 352, 272]
    assert result["vlm_fine_anchor_grid_roi_bbox_xyxy"] == [32, 32, 112, 112]
    assert result["vlm_fine_anchor_inside_coarse_cell"] is True
    assert result["locked_target_center_xy"] == [270.0, 190.0]
    assert result["locked_target_bbox_xyxy"] == [260, 180, 280, 200]


def test_phase24_vlm_coarse_to_fine_anchor_grounding_blocks_on_fine_failure(tmp_path, monkeypatch):
    image_path = tmp_path / "vlm_coarse_to_fine_top.png"
    Image.new("RGB", (640, 480), color=(120, 120, 120)).save(image_path)

    def fake_capture_multiview_frames(**kwargs):
        del kwargs
        return (
            {
                "camera_profile": "test_profile",
                "geometry_camera": "top",
                "enabled_camera_roles": ["top"],
                "camera_results": {
                    "top": {
                        "role": "top",
                        "image_path": str(image_path),
                        "metadata_path": str(tmp_path / "top.json"),
                        "source_type": "opencv",
                        "available": True,
                        "frame_width": 640,
                        "frame_height": 480,
                        "mean_brightness": 120.0,
                    }
                },
            },
            [],
        )

    responses = iter(
        [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "selected_cell": "D3",
                            "confidence": 0.91,
                            "reason": "coarse",
                        }
                    )
                }
            },
            {
                "message": {
                    "content": json.dumps(
                        {
                            "selected_cell": None,
                            "confidence": 0.1,
                            "reason": "fine failed",
                        }
                    )
                }
            },
        ]
    )

    def fake_preflight(self):
        return True, ""

    def fake_chat(self, prompt, image_paths):
        del prompt, image_paths
        return next(responses)

    monkeypatch.setattr(
        so101_vlm_primitive_motion_module,
        "_capture_multiview_frames",
        fake_capture_multiview_frames,
        raising=True,
    )
    monkeypatch.setattr(OllamaVLMClient, "preflight_check", fake_preflight, raising=True)
    monkeypatch.setattr(OllamaVLMClient, "chat", fake_chat, raising=True)

    result = so101_vlm_primitive_motion_module._run_vlm_coarse_to_fine_anchor_grounding(
        instruction="Move to the red block.",
        target_name="red block",
        capture_dir=tmp_path,
        camera_role="overhead",
        camera_config="results/camera_config.json",
        camera_index=0,
        camera_profile=None,
        camera_profiles_path=None,
        geometry_camera="top",
        vlm_backend="ollama",
        vlm_config_path="configs/so101_lab/vlm/scene_observer_v1.json",
        ollama_endpoint="http://localhost:11434/api/chat",
        vlm_model="llava",
        coarse_rows=6,
        coarse_cols=8,
        fine_rows=4,
        fine_cols=4,
        fine_expand_scale=1.8,
        coarse_min_confidence=0.5,
        fine_min_confidence=0.4,
        label_style="margin",
    )

    assert result["target_grounding_failed"] == "fine_grid_failed"


def test_phase24_run_reach_vlm_grid_anchor_blocks_when_grounding_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(
        so101_vlm_primitive_motion_module,
        "_run_vlm_grid_anchor_grounding",
        lambda **kwargs: {
            "target_grounding_mode": "vlm_grid_anchor",
            "vlm_grid_anchor_valid": False,
            "vlm_grid_anchor_cell": None,
            "vlm_grid_anchor_confidence": 0.0,
            "vlm_grid_anchor_reason": "",
            "vlm_grid_anchor_center_xy": None,
            "vlm_grid_anchor_debug_image_path": None,
            "vlm_grid_anchor_raw_response": "",
            "vlm_grid_anchor_parse_error": "",
            "target_grounding_failed": "bootstrap_no_cell_selected",
            "capture_summary": {"top_frame_path": "", "top_frame_available": False},
        },
        raising=True,
    )

    summary, _, _ = so101_vlm_primitive_motion_module.run_so101_vlm_primitive_reach(
        instruction="Move to the red block.",
        target_name="red block",
        selection_mode="vector_policy",
        target_grounding_mode="vlm_grid_anchor",
        dry_run=True,
        max_steps=1,
        log_dir=tmp_path,
    )

    assert summary["executed"] is False
    assert summary["execution_block_reason"] == "target_grounding_failed"
    assert summary["target_grounding_mode"] == "vlm_grid_anchor"
    assert summary["target_grounding_failed"] == "bootstrap_no_cell_selected"


def test_phase24_run_reach_vlm_grid_anchor_logs_anchor_in_summary(tmp_path, monkeypatch):
    grounding_dir = tmp_path / "grounding"
    capture_dir = tmp_path / "captures"
    grounding_dir.mkdir(parents=True, exist_ok=True)
    capture_dir.mkdir(parents=True, exist_ok=True)
    debug_image_path = capture_dir / "step_000_detection_debug.png"
    Image.new("RGB", (640, 480), color=(0, 0, 0)).save(debug_image_path)
    top_image_path = capture_dir / "step_000_top_original.png"
    Image.new("RGB", (640, 480), color=(50, 50, 50)).save(top_image_path)

    monkeypatch.setattr(
        so101_vlm_primitive_motion_module,
        "_run_vlm_grid_anchor_grounding",
        lambda **kwargs: {
            "target_grounding_mode": "vlm_grid_anchor",
            "vlm_grid_anchor_valid": True,
            "vlm_grid_anchor_cell": "D3",
            "vlm_grid_anchor_confidence": 0.88,
            "vlm_grid_anchor_reason": "target seen in D3",
            "vlm_grid_anchor_center_xy": [280.0, 200.0],
            "vlm_grid_anchor_bbox_xyxy": [240, 160, 320, 240],
            "vlm_grid_anchor_debug_image_path": str(capture_dir / "vlm_grid_anchor_debug.png"),
            "vlm_grid_anchor_raw_response": "{\"selected_cell\":\"D3\"}",
            "vlm_grid_anchor_parse_error": "",
            "target_grounding_failed": None,
            "capture_summary": {"top_frame_path": str(top_image_path), "top_frame_available": True},
        },
        raising=True,
    )

    def fake_capture_multiview_frames(**kwargs):
        del kwargs
        return (
            {
                "camera_profile": "test_profile",
                "geometry_camera": "top",
                "enabled_camera_roles": ["top"],
                "camera_results": {
                    "top": {
                        "role": "top",
                        "image_path": str(top_image_path),
                        "metadata_path": str(capture_dir / "top.json"),
                        "source_type": "opencv",
                        "available": True,
                        "frame_width": 640,
                        "frame_height": 480,
                        "mean_brightness": 50.0,
                    }
                },
            },
            [],
        )

    def fake_load_live_grounding_summary(**kwargs):
        path = grounding_dir / "summary.json"
        md_path = grounding_dir / "summary.md"
        locked_target_state = kwargs.get("locked_target_state") or {}
        summary = {
            "camera_profile": "test_profile",
            "geometry_camera": "top",
            "enabled_camera_roles": ["top"],
            "original_image_path": str(top_image_path),
            "image_path": str(top_image_path),
            "capture_path": str(top_image_path),
            "top_frame_path": str(top_image_path),
            "top_frame_available": True,
            "top_source_type": "opencv",
            "top_frame_width": 640,
            "top_frame_height": 480,
            "top_camera_available": True,
            "detection_debug_image_path": str(debug_image_path),
            "vlm_candidate_image_path": str(debug_image_path),
            "target_profile_name": "auto_bootstrap",
            "target_label": "red block",
            "selected_gripper_marker_center_xy": [300.0, 210.0],
            "selected_gripper_marker_bbox_xyxy": [290, 200, 310, 220],
            "marker_lost_count": 0,
            "locked_target_center_xy": locked_target_state.get("locked_target_center_xy"),
            "locked_target_bbox_xyxy": locked_target_state.get("locked_target_bbox_xyxy"),
            "locked_target_source_phase": locked_target_state.get("locked_target_source_phase", "vlm_grid_anchor"),
            "locked_target_source_step": locked_target_state.get("locked_target_source_step", "vlm_grid_anchor"),
            "locked_target_confidence": locked_target_state.get("locked_target_confidence", 0.88),
            "locked_target_active": bool(locked_target_state.get("locked_target_center_xy")),
            "image_width": 640,
            "image_height": 480,
            "pregrasp_dx_px": -20.0,
            "pregrasp_dy_px": -10.0,
            "selected_geometry_action": "stop",
            "geometry_action": "stop",
            "stop_reason": "vector_policy_stop",
            "inside_expanded_bbox": False,
            "center_stop_condition_met": False,
            "marker_passed_target_y": False,
            "vlm_called_this_step": False,
            "vlm_call_reason": "",
            "target_selection_source": "locked_target",
            "marker_selection_source": "opencv_tracking",
        }
        path.write_text(json.dumps(summary), encoding="utf-8")
        md_path.write_text("# grounding\n", encoding="utf-8")
        return summary, path, md_path

    monkeypatch.setattr(
        so101_vlm_primitive_motion_module,
        "_capture_multiview_frames",
        fake_capture_multiview_frames,
        raising=True,
    )
    monkeypatch.setattr(
        so101_vlm_primitive_motion_module,
        "_load_live_grounding_summary",
        fake_load_live_grounding_summary,
        raising=True,
    )

    summary, _, _ = so101_vlm_primitive_motion_module.run_so101_vlm_primitive_reach(
        instruction="Move to the red block.",
        target_name="red block",
        selection_mode="vector_policy",
        target_grounding_mode="vlm_grid_anchor",
        dry_run=True,
        max_steps=1,
        log_dir=tmp_path,
    )

    assert summary["target_grounding_mode"] == "vlm_grid_anchor"
    assert summary["target_profile_used"] is False
    assert summary["target_profile_mode"] == "grid_anchor_only"
    assert summary["vlm_grid_anchor_cell"] == "D3"
    assert summary["locked_target_center_xy"] == [280.0, 200.0]


def test_phase24_run_reach_vlm_coarse_to_fine_anchor_logs_anchor_in_summary(tmp_path, monkeypatch):
    grounding_dir = tmp_path / "grounding"
    capture_dir = tmp_path / "captures"
    grounding_dir.mkdir(parents=True, exist_ok=True)
    capture_dir.mkdir(parents=True, exist_ok=True)
    debug_image_path = capture_dir / "step_000_detection_debug.png"
    Image.new("RGB", (640, 480), color=(0, 0, 0)).save(debug_image_path)
    top_image_path = capture_dir / "step_000_top_original.png"
    Image.new("RGB", (640, 480), color=(50, 50, 50)).save(top_image_path)

    monkeypatch.setattr(
        so101_vlm_primitive_motion_module,
        "_run_vlm_coarse_to_fine_anchor_grounding",
        lambda **kwargs: {
            "target_grounding_mode": "vlm_coarse_to_fine_anchor",
            "vlm_coarse_anchor_cell": "D3",
            "vlm_coarse_anchor_confidence": 0.9,
            "vlm_coarse_anchor_center_xy": [280.0, 200.0],
            "vlm_coarse_anchor_cell_bbox_xyxy": [240, 160, 320, 240],
            "vlm_coarse_anchor_debug_image_path": str(capture_dir / "vlm_coarse_anchor_debug.png"),
            "vlm_coarse_anchor_raw_response": "{\"selected_cell\":\"D3\"}",
            "vlm_fine_anchor_cell": "B2",
            "vlm_fine_anchor_confidence": 0.8,
            "vlm_fine_anchor_center_xy": [270.0, 190.0],
            "vlm_fine_anchor_crop_bbox_xyxy": [208, 128, 352, 272],
            "vlm_fine_anchor_context_crop_bbox_xyxy": [208, 128, 352, 272],
            "vlm_fine_anchor_grid_roi_bbox_xyxy": [32, 32, 112, 112],
            "vlm_fine_anchor_inside_coarse_cell": True,
            "vlm_fine_anchor_debug_image_path": str(capture_dir / "vlm_fine_anchor_debug.png"),
            "vlm_fine_anchor_raw_response": "{\"selected_cell\":\"B2\"}",
            "locked_target_center_xy": [270.0, 190.0],
            "locked_target_bbox_xyxy": [260, 180, 280, 200],
            "target_grounding_failed": None,
            "locked_target_source": "vlm_coarse_to_fine_anchor",
            "capture_summary": {"top_frame_path": str(top_image_path), "top_frame_available": True},
        },
        raising=True,
    )

    def fake_capture_multiview_frames(**kwargs):
        del kwargs
        return (
            {
                "camera_profile": "test_profile",
                "geometry_camera": "top",
                "enabled_camera_roles": ["top"],
                "camera_results": {
                    "top": {
                        "role": "top",
                        "image_path": str(top_image_path),
                        "metadata_path": str(capture_dir / "top.json"),
                        "source_type": "opencv",
                        "available": True,
                        "frame_width": 640,
                        "frame_height": 480,
                        "mean_brightness": 50.0,
                    }
                },
            },
            [],
        )

    def fake_load_live_grounding_summary(**kwargs):
        path = grounding_dir / "summary.json"
        md_path = grounding_dir / "summary.md"
        locked_target_state = kwargs.get("locked_target_state") or {}
        summary = {
            "camera_profile": "test_profile",
            "geometry_camera": "top",
            "enabled_camera_roles": ["top"],
            "original_image_path": str(top_image_path),
            "image_path": str(top_image_path),
            "capture_path": str(top_image_path),
            "top_frame_path": str(top_image_path),
            "top_frame_available": True,
            "top_source_type": "opencv",
            "top_frame_width": 640,
            "top_frame_height": 480,
            "top_camera_available": True,
            "detection_debug_image_path": str(debug_image_path),
            "vlm_candidate_image_path": str(debug_image_path),
            "target_profile_name": "auto_bootstrap",
            "target_label": "red block",
            "selected_gripper_marker_center_xy": [300.0, 210.0],
            "selected_gripper_marker_bbox_xyxy": [290, 200, 310, 220],
            "marker_lost_count": 0,
            "locked_target_center_xy": locked_target_state.get("locked_target_center_xy"),
            "locked_target_bbox_xyxy": locked_target_state.get("locked_target_bbox_xyxy"),
            "locked_target_source_phase": locked_target_state.get("locked_target_source_phase", "vlm_coarse_to_fine_anchor"),
            "locked_target_source_step": locked_target_state.get("locked_target_source_step", "vlm_coarse_to_fine_anchor"),
            "locked_target_confidence": locked_target_state.get("locked_target_confidence", 0.8),
            "locked_target_active": bool(locked_target_state.get("locked_target_center_xy")),
            "image_width": 640,
            "image_height": 480,
            "pregrasp_dx_px": -20.0,
            "pregrasp_dy_px": -10.0,
            "selected_geometry_action": "stop",
            "geometry_action": "stop",
            "stop_reason": "vector_policy_stop",
            "inside_expanded_bbox": False,
            "center_stop_condition_met": False,
            "marker_passed_target_y": False,
            "vlm_called_this_step": False,
            "vlm_call_reason": "",
            "target_selection_source": "locked_target",
            "marker_selection_source": "opencv_tracking",
        }
        path.write_text(json.dumps(summary), encoding="utf-8")
        md_path.write_text("# grounding\n", encoding="utf-8")
        return summary, path, md_path

    monkeypatch.setattr(
        so101_vlm_primitive_motion_module,
        "_capture_multiview_frames",
        fake_capture_multiview_frames,
        raising=True,
    )
    monkeypatch.setattr(
        so101_vlm_primitive_motion_module,
        "_load_live_grounding_summary",
        fake_load_live_grounding_summary,
        raising=True,
    )

    summary, _, _ = so101_vlm_primitive_motion_module.run_so101_vlm_primitive_reach(
        instruction="Move to the red block.",
        target_name="red block",
        target_profile_name="blue_marked_sponge",
        selection_mode="vector_policy",
        target_grounding_mode="vlm_coarse_to_fine_anchor",
        dry_run=True,
        max_steps=1,
        log_dir=tmp_path,
    )

    assert summary["target_grounding_mode"] == "vlm_coarse_to_fine_anchor"
    assert summary["target_profile_used"] is False
    assert summary["grounding_target_profile_used"] is False
    assert summary["motion_target_profile_name"] == "blue_marked_sponge"
    assert summary["motion_target_profile_used"] is True
    assert summary["target_profile_mode"] == "grid_anchor_only"
    assert summary["vlm_coarse_anchor_cell"] == "D3"
    assert summary["vlm_fine_anchor_cell"] == "B2"
    assert summary["vlm_coarse_anchor_cell_bbox_xyxy"] == [240, 160, 320, 240]
    assert summary["vlm_fine_anchor_context_crop_bbox_xyxy"] == [208, 128, 352, 272]
    assert summary["vlm_fine_anchor_grid_roi_bbox_xyxy"] == [32, 32, 112, 112]
    assert summary["vlm_fine_anchor_inside_coarse_cell"] is True
    assert summary["locked_target_center_xy"] == [270.0, 190.0]


def test_phase24_target_grounding_mode_does_not_change_motion_stack_pre_primitive(tmp_path, monkeypatch):
    grounding_dir = tmp_path / "grounding"
    capture_dir = tmp_path / "captures"
    grounding_dir.mkdir(parents=True, exist_ok=True)
    capture_dir.mkdir(parents=True, exist_ok=True)
    debug_image_path = capture_dir / "step_000_detection_debug.png"
    Image.new("RGB", (640, 480), color=(0, 0, 0)).save(debug_image_path)
    top_image_path = capture_dir / "step_000_top_original.png"
    Image.new("RGB", (640, 480), color=(50, 50, 50)).save(top_image_path)

    def fake_capture_multiview_frames(**kwargs):
        del kwargs
        return (
            {
                "camera_profile": "test_profile",
                "geometry_camera": "top",
                "enabled_camera_roles": ["top"],
                "camera_results": {
                    "top": {
                        "role": "top",
                        "image_path": str(top_image_path),
                        "metadata_path": str(capture_dir / "top.json"),
                        "source_type": "opencv",
                        "available": True,
                        "frame_width": 640,
                        "frame_height": 480,
                        "mean_brightness": 50.0,
                    }
                },
            },
            [],
        )

    def fake_load_live_grounding_summary(**kwargs):
        path = grounding_dir / "summary.json"
        md_path = grounding_dir / "summary.md"
        locked_target_state = kwargs.get("locked_target_state") or {}
        summary = {
            "camera_profile": "test_profile",
            "geometry_camera": "top",
            "enabled_camera_roles": ["top"],
            "original_image_path": str(top_image_path),
            "image_path": str(top_image_path),
            "capture_path": str(top_image_path),
            "top_frame_path": str(top_image_path),
            "top_frame_available": True,
            "top_source_type": "opencv",
            "top_frame_width": 640,
            "top_frame_height": 480,
            "top_camera_available": True,
            "detection_debug_image_path": str(debug_image_path),
            "vlm_candidate_image_path": str(debug_image_path),
            "target_profile_name": "blue_marked_sponge",
            "target_label": "blue marked sponge",
            "selected_gripper_marker_center_xy": [300.0, 210.0],
            "selected_gripper_marker_bbox_xyxy": [290, 200, 310, 220],
            "marker_lost_count": 0,
            "locked_target_center_xy": locked_target_state.get("locked_target_center_xy", [280.0, 200.0]),
            "locked_target_bbox_xyxy": locked_target_state.get("locked_target_bbox_xyxy", [240, 160, 320, 240]),
            "locked_target_source_phase": locked_target_state.get("locked_target_source_phase", "step_loop"),
            "locked_target_source_step": locked_target_state.get("locked_target_source_step", 0),
            "locked_target_confidence": locked_target_state.get("locked_target_confidence", 0.88),
            "locked_target_active": True,
            "image_width": 640,
            "image_height": 480,
            "pregrasp_dx_px": 0.0,
            "pregrasp_dy_px": 0.0,
            "selected_geometry_action": "stop",
            "geometry_action": "stop",
            "stop_reason": "vector_policy_stop",
            "inside_expanded_bbox": False,
            "center_stop_condition_met": False,
            "marker_passed_target_y": False,
            "vlm_called_this_step": False,
            "vlm_call_reason": "",
            "target_selection_source": "locked_target",
            "marker_selection_source": "opencv_tracking",
        }
        path.write_text(json.dumps(summary), encoding="utf-8")
        md_path.write_text("# grounding\n", encoding="utf-8")
        return summary, path, md_path

    monkeypatch.setattr(
        so101_vlm_primitive_motion_module,
        "_capture_multiview_frames",
        fake_capture_multiview_frames,
        raising=True,
    )
    monkeypatch.setattr(
        so101_vlm_primitive_motion_module,
        "_load_live_grounding_summary",
        fake_load_live_grounding_summary,
        raising=True,
    )
    monkeypatch.setattr(
        so101_vlm_primitive_motion_module,
        "_run_vlm_coarse_to_fine_anchor_grounding",
        lambda **kwargs: {
            "target_grounding_mode": "vlm_coarse_to_fine_anchor",
            "vlm_coarse_anchor_cell": "D3",
            "vlm_coarse_anchor_confidence": 0.9,
            "vlm_coarse_anchor_center_xy": [280.0, 200.0],
            "vlm_coarse_anchor_cell_bbox_xyxy": [240, 160, 320, 240],
            "vlm_coarse_anchor_debug_image_path": str(capture_dir / "vlm_coarse_anchor_debug.png"),
            "vlm_coarse_anchor_raw_response": "{\"selected_cell\":\"D3\"}",
            "vlm_fine_anchor_cell": "B2",
            "vlm_fine_anchor_confidence": 0.8,
            "vlm_fine_anchor_center_xy": [270.0, 190.0],
            "vlm_fine_anchor_crop_bbox_xyxy": [208, 128, 352, 272],
            "vlm_fine_anchor_context_crop_bbox_xyxy": [208, 128, 352, 272],
            "vlm_fine_anchor_grid_roi_bbox_xyxy": [32, 32, 112, 112],
            "vlm_fine_anchor_inside_coarse_cell": True,
            "vlm_fine_anchor_debug_image_path": str(capture_dir / "vlm_fine_anchor_debug.png"),
            "vlm_fine_anchor_raw_response": "{\"selected_cell\":\"B2\"}",
            "locked_target_center_xy": [270.0, 190.0],
            "locked_target_bbox_xyxy": [260, 180, 280, 200],
            "target_grounding_failed": None,
            "locked_target_source": "vlm_coarse_to_fine_anchor",
            "capture_summary": {"top_frame_path": str(top_image_path), "top_frame_available": True},
        },
        raising=True,
    )

    common_kwargs = dict(
        instruction="Move to the blue sponge.",
        target_name="blue sponge",
        target_profile_name="blue_marked_sponge",
        selection_mode="vector_policy",
        primitive_source="leader_recorded",
        dry_run=True,
        max_steps=1,
        log_dir=tmp_path,
    )
    baseline_summary, _, _ = so101_vlm_primitive_motion_module.run_so101_vlm_primitive_reach(
        target_grounding_mode="profile_cv",
        **common_kwargs,
    )
    coarse_summary, _, _ = so101_vlm_primitive_motion_module.run_so101_vlm_primitive_reach(
        target_grounding_mode="vlm_coarse_to_fine_anchor",
        **common_kwargs,
    )

    assert baseline_summary["pre_primitive_name"] == "reach_start_pose_pen_v1"
    assert coarse_summary["pre_primitive_name"] == baseline_summary["pre_primitive_name"]
    assert coarse_summary["pre_primitive_source"] == baseline_summary["pre_primitive_source"]
    assert coarse_summary["primitive_source"] == baseline_summary["primitive_source"] == "leader_recorded"
    assert coarse_summary["primitive_vector_map_path"] == baseline_summary["primitive_vector_map_path"]
    assert coarse_summary["grounding_target_profile_used"] is False
    assert coarse_summary["motion_target_profile_name"] == "blue_marked_sponge"
    assert coarse_summary["motion_target_profile_used"] is True


def test_phase24_vlm_candidate_anchor_grounding_selects_candidate_center(tmp_path, monkeypatch):
    capture_dir = tmp_path / "captures"
    capture_dir.mkdir(parents=True, exist_ok=True)
    top_image_path = capture_dir / "top.png"
    Image.new("RGB", (640, 480), color=(120, 120, 120)).save(top_image_path)

    def fake_capture_multiview_frames(**kwargs):
        del kwargs
        return (
            {
                "camera_profile": "test_profile",
                "geometry_camera": "top",
                "enabled_camera_roles": ["top"],
                "camera_results": {
                    "top": {
                        "role": "top",
                        "image_path": str(top_image_path),
                        "metadata_path": str(capture_dir / "top.json"),
                        "source_type": "opencv",
                        "available": True,
                        "frame_width": 640,
                        "frame_height": 480,
                    }
                },
            },
            [],
        )

    monkeypatch.setattr(
        so101_vlm_primitive_motion_module,
        "_capture_multiview_frames",
        fake_capture_multiview_frames,
        raising=True,
    )
    monkeypatch.setattr(
        so101_vlm_primitive_motion_module,
        "_create_scene_observer_visual_inputs",
        lambda *args, **kwargs: {"cv_target_candidates": [], "vlm_candidate_image_path": str(capture_dir / "unused.png")},
        raising=True,
    )
    monkeypatch.setattr(
        so101_vlm_primitive_motion_module,
        "_generate_generic_object_proposals",
        lambda *args, **kwargs: (
            [
                {
                    "candidate_id": "target_candidate_01",
                    "bbox_xyxy": [120, 180, 200, 260],
                    "center_xy": [160.0, 220.0],
                    "area_px": 6400.0,
                    "aspect_ratio": 1.0,
                    "dominant_color": "red",
                    "shape_type": "rectangular",
                    "elongated_score": 0.1,
                    "rectangular_score": 0.9,
                    "candidate_score": 0.6,
                },
                {
                    "candidate_id": "target_candidate_02",
                    "bbox_xyxy": [260, 140, 360, 240],
                    "center_xy": [310.0, 190.0],
                    "area_px": 10000.0,
                    "aspect_ratio": 1.0,
                    "dominant_color": "yellow",
                    "shape_type": "rectangular",
                    "elongated_score": 0.1,
                    "rectangular_score": 0.95,
                    "candidate_score": 0.8,
                },
            ],
            [],
        ),
        raising=True,
    )
    monkeypatch.setattr(
        so101_vlm_primitive_motion_module,
        "_call_vlm_candidate_anchor_selector",
        lambda **kwargs: {
            "status": "success",
            "payload": {
                "message": {
                    "content": json.dumps(
                        {
                            "selected_candidate_id": "target_candidate_02",
                            "confidence": 0.88,
                            "target_match": True,
                            "selected_object_description": "yellow sponge",
                            "reason": "Best tabletop match.",
                            "rejected_candidates": ["target_candidate_01"],
                        }
                    )
                }
            },
        },
        raising=True,
    )

    result = so101_vlm_primitive_motion_module._run_vlm_candidate_anchor_grounding(
        instruction="Move to the yellow sponge.",
        target_name="yellow sponge",
        capture_dir=capture_dir,
        camera_role="overhead",
        camera_config=None,
        camera_index=None,
        camera_profile=None,
        camera_profiles_path=None,
        geometry_camera="top",
        vlm_backend="mock",
        vlm_config_path=None,
        ollama_endpoint=None,
        vlm_model=None,
        target_search_roi=[100, 100, 500, 420],
        excluded_regions=[[0, 0, 80, 480]],
        min_confidence=0.5,
    )

    assert result["target_grounding_failed"] is None
    assert result["selected_candidate_id"] == "target_candidate_02"
    assert result["selected_candidate_confidence"] == 0.88
    assert result["selected_candidate_target_match"] is True
    assert result["selected_candidate_center_xy"] == [310.0, 190.0]
    assert result["locked_target_center_xy"] == [310.0, 190.0]
    assert result["candidate_ids"] == ["target_candidate_01", "target_candidate_02"]
    assert result["candidate_features"][1]["dominant_color"] == "yellow"


def test_phase24_vlm_candidate_anchor_grounding_uses_default_roi_when_unspecified(tmp_path, monkeypatch):
    capture_dir = tmp_path / "captures"
    capture_dir.mkdir(parents=True, exist_ok=True)
    top_image_path = capture_dir / "top.png"
    Image.new("RGB", (640, 480), color=(120, 120, 120)).save(top_image_path)
    seen: dict[str, object] = {}

    def fake_capture_multiview_frames(**kwargs):
        del kwargs
        return (
            {
                "camera_profile": "test_profile",
                "geometry_camera": "top",
                "enabled_camera_roles": ["top"],
                "camera_results": {
                    "top": {
                        "role": "top",
                        "image_path": str(top_image_path),
                        "metadata_path": str(capture_dir / "top.json"),
                        "source_type": "opencv",
                        "available": True,
                        "frame_width": 640,
                        "frame_height": 480,
                    }
                },
            },
            [],
        )

    def fake_generate_generic_object_proposals(*args, **kwargs):
        seen["roi_xyxy"] = kwargs.get("roi_xyxy")
        seen["excluded_regions"] = kwargs.get("excluded_regions")
        return (
            [
                {
                    "candidate_id": "target_candidate_01",
                    "bbox_xyxy": [170, 270, 230, 330],
                    "center_xy": [200.0, 300.0],
                    "area_px": 3600.0,
                    "aspect_ratio": 1.0,
                    "dominant_color": "blue",
                    "shape_type": "rectangular",
                    "elongated_score": 0.0,
                    "rectangular_score": 0.9,
                    "candidate_score": 0.9,
                }
            ],
            [],
        )

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "_capture_multiview_frames", fake_capture_multiview_frames, raising=True)
    monkeypatch.setattr(
        so101_vlm_primitive_motion_module,
        "_create_scene_observer_visual_inputs",
        lambda *args, **kwargs: {"cv_target_candidates": [], "vlm_candidate_image_path": str(capture_dir / "unused.png")},
        raising=True,
    )
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "_generate_generic_object_proposals", fake_generate_generic_object_proposals, raising=True)
    monkeypatch.setattr(
        so101_vlm_primitive_motion_module,
        "_call_vlm_candidate_anchor_selector",
        lambda **kwargs: {
            **({"seen_image_paths": kwargs.get("image_paths")} if False else {}),
            "status": "success",
            "payload": {
                "message": {
                    "content": json.dumps(
                        {
                            "selected_candidate_id": "target_candidate_01",
                            "confidence": 0.9,
                            "target_match": True,
                            "selected_object_description": "blue sponge",
                            "reason": "best match",
                            "rejected_candidates": [],
                        }
                    )
                }
            },
        },
        raising=True,
    )

    result = so101_vlm_primitive_motion_module._run_vlm_candidate_anchor_grounding(
        instruction="Move to the blue sponge.",
        target_name="blue sponge",
        capture_dir=capture_dir,
        camera_role="overhead",
        camera_config=None,
        camera_index=None,
        camera_profile=None,
        camera_profiles_path=None,
        geometry_camera="top",
        vlm_backend="mock",
        vlm_config_path=None,
        ollama_endpoint=None,
        vlm_model=None,
        target_search_roi=None,
        excluded_regions=[],
        min_confidence=0.5,
    )

    assert seen["roi_xyxy"] == [120, 70, 360, 380]
    assert result["target_search_roi"] == [120, 70, 360, 380]
    assert result["candidate_anchor_debug_image_path"]
    assert result["full_scene_candidate_image_path"] == str(capture_dir / "vlm_candidate_anchor_debug.png")
    assert result["vlm_candidate_anchor_image_paths_used"] == [str(capture_dir / "vlm_candidate_anchor_debug.png")]


def test_phase24_vlm_candidate_anchor_grounding_reports_vlm_api_error_without_crashing(tmp_path, monkeypatch):
    capture_dir = tmp_path / "captures"
    capture_dir.mkdir(parents=True, exist_ok=True)
    top_image_path = capture_dir / "top.png"
    Image.new("RGB", (640, 480), color=(120, 120, 120)).save(top_image_path)

    def fake_capture_multiview_frames(**kwargs):
        del kwargs
        return (
            {
                "camera_profile": "test_profile",
                "geometry_camera": "top",
                "enabled_camera_roles": ["top"],
                "camera_results": {
                    "top": {
                        "role": "top",
                        "image_path": str(top_image_path),
                        "metadata_path": str(capture_dir / "top.json"),
                        "source_type": "opencv",
                        "available": True,
                        "frame_width": 640,
                        "frame_height": 480,
                    }
                },
            },
            [],
        )

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "_capture_multiview_frames", fake_capture_multiview_frames, raising=True)
    monkeypatch.setattr(
        so101_vlm_primitive_motion_module,
        "_create_scene_observer_visual_inputs",
        lambda *args, **kwargs: {"cv_target_candidates": [], "vlm_candidate_image_path": str(capture_dir / "unused.png")},
        raising=True,
    )
    monkeypatch.setattr(
        so101_vlm_primitive_motion_module,
        "_generate_generic_object_proposals",
        lambda *args, **kwargs: (
            [
                {
                    "candidate_id": "target_candidate_01",
                    "bbox_xyxy": [170, 270, 230, 330],
                    "center_xy": [200.0, 300.0],
                    "area_px": 3600.0,
                    "aspect_ratio": 1.0,
                    "dominant_color": "blue",
                    "shape_type": "rectangular",
                    "elongated_score": 0.0,
                    "rectangular_score": 0.9,
                    "candidate_score": 0.9,
                }
            ],
            [],
        ),
        raising=True,
    )
    monkeypatch.setattr(
        so101_vlm_primitive_motion_module,
        "_call_vlm_candidate_anchor_selector",
        lambda **kwargs: {"status": "error", "error": "400 Client Error: Bad Request response_body={\"error\":\"bad image payload\"}"},
        raising=True,
    )

    result = so101_vlm_primitive_motion_module._run_vlm_candidate_anchor_grounding(
        instruction="Move to the blue sponge.",
        target_name="blue sponge",
        capture_dir=capture_dir,
        camera_role="overhead",
        camera_config=None,
        camera_index=None,
        camera_profile=None,
        camera_profiles_path=None,
        geometry_camera="top",
        vlm_backend="ollama",
        vlm_config_path=None,
        ollama_endpoint=None,
        vlm_model=None,
        target_search_roi=None,
        excluded_regions=[],
        min_confidence=0.5,
    )

    assert result["target_grounding_failed"] == "vlm_api_error"
    assert "400 Client Error" in result["vlm_candidate_anchor_error"]
    assert result["vlm_candidate_anchor_image_paths_used"] == [str(capture_dir / "vlm_candidate_anchor_debug.png")]
    assert result["vlm_candidate_anchor_prompt_text_path"] == str(capture_dir / "vlm_candidate_anchor_prompt.txt")


def test_phase24_run_reach_vlm_candidate_anchor_logs_summary_and_keeps_motion_stack(tmp_path, monkeypatch):
    grounding_dir = tmp_path / "grounding"
    capture_dir = tmp_path / "captures"
    grounding_dir.mkdir(parents=True, exist_ok=True)
    capture_dir.mkdir(parents=True, exist_ok=True)
    debug_image_path = capture_dir / "step_000_detection_debug.png"
    Image.new("RGB", (640, 480), color=(0, 0, 0)).save(debug_image_path)
    top_image_path = capture_dir / "step_000_top_original.png"
    Image.new("RGB", (640, 480), color=(50, 50, 50)).save(top_image_path)

    def fake_capture_multiview_frames(**kwargs):
        del kwargs
        return (
            {
                "camera_profile": "test_profile",
                "geometry_camera": "top",
                "enabled_camera_roles": ["top"],
                "camera_results": {
                    "top": {
                        "role": "top",
                        "image_path": str(top_image_path),
                        "metadata_path": str(capture_dir / "top.json"),
                        "source_type": "opencv",
                        "available": True,
                        "frame_width": 640,
                        "frame_height": 480,
                        "mean_brightness": 50.0,
                    }
                },
            },
            [],
        )

    def fake_load_live_grounding_summary(**kwargs):
        path = grounding_dir / "summary.json"
        md_path = grounding_dir / "summary.md"
        locked_target_state = kwargs.get("locked_target_state") or {}
        summary = {
            "camera_profile": "test_profile",
            "geometry_camera": "top",
            "enabled_camera_roles": ["top"],
            "original_image_path": str(top_image_path),
            "image_path": str(top_image_path),
            "capture_path": str(top_image_path),
            "top_frame_path": str(top_image_path),
            "top_frame_available": True,
            "top_source_type": "opencv",
            "top_frame_width": 640,
            "top_frame_height": 480,
            "top_camera_available": True,
            "detection_debug_image_path": str(debug_image_path),
            "vlm_candidate_image_path": str(debug_image_path),
            "target_profile_name": "blue_marked_sponge",
            "target_label": "blue marked sponge",
            "selected_gripper_marker_center_xy": [300.0, 210.0],
            "selected_gripper_marker_bbox_xyxy": [290, 200, 310, 220],
            "marker_lost_count": 0,
            "locked_target_center_xy": locked_target_state.get("locked_target_center_xy", [310.0, 190.0]),
            "locked_target_bbox_xyxy": locked_target_state.get("locked_target_bbox_xyxy", [260, 140, 360, 240]),
            "locked_target_source_phase": locked_target_state.get("locked_target_source_phase", "vlm_candidate_anchor"),
            "locked_target_source_step": locked_target_state.get("locked_target_source_step", "vlm_candidate_anchor"),
            "locked_target_confidence": locked_target_state.get("locked_target_confidence", 0.88),
            "locked_target_active": True,
            "image_width": 640,
            "image_height": 480,
            "pregrasp_dx_px": 0.0,
            "pregrasp_dy_px": 0.0,
            "selected_geometry_action": "stop",
            "geometry_action": "stop",
            "stop_reason": "vector_policy_stop",
            "inside_expanded_bbox": False,
            "center_stop_condition_met": False,
            "marker_passed_target_y": False,
            "vlm_called_this_step": False,
            "vlm_call_reason": "",
            "target_selection_source": "locked_target",
            "marker_selection_source": "opencv_tracking",
        }
        path.write_text(json.dumps(summary), encoding="utf-8")
        md_path.write_text("# grounding\n", encoding="utf-8")
        return summary, path, md_path

    monkeypatch.setattr(
        so101_vlm_primitive_motion_module,
        "_capture_multiview_frames",
        fake_capture_multiview_frames,
        raising=True,
    )
    monkeypatch.setattr(
        so101_vlm_primitive_motion_module,
        "_load_live_grounding_summary",
        fake_load_live_grounding_summary,
        raising=True,
    )
    monkeypatch.setattr(
        so101_vlm_primitive_motion_module,
        "_run_vlm_candidate_anchor_grounding",
        lambda **kwargs: {
            "target_grounding_mode": "vlm_candidate_anchor",
            "target_search_roi": [120, 100, 520, 420],
            "excluded_regions": [[0, 0, 100, 480]],
            "candidate_ids": ["target_candidate_01", "target_candidate_02"],
            "candidate_bboxes": [[120, 180, 200, 260], [260, 140, 360, 240]],
            "candidate_centers": [[160.0, 220.0], [310.0, 190.0]],
            "candidate_features": [
                {
                    "candidate_id": "target_candidate_01",
                    "bbox_xyxy": [120, 180, 200, 260],
                    "center_xy": [160.0, 220.0],
                    "area": 6400.0,
                    "aspect_ratio": 1.0,
                    "dominant_color": "red",
                    "shape_type": "rectangular",
                    "elongated_score": 0.1,
                    "rectangular_score": 0.9,
                },
                {
                    "candidate_id": "target_candidate_02",
                    "bbox_xyxy": [260, 140, 360, 240],
                    "center_xy": [310.0, 190.0],
                    "area": 10000.0,
                    "aspect_ratio": 1.0,
                    "dominant_color": "yellow",
                    "shape_type": "rectangular",
                    "elongated_score": 0.1,
                    "rectangular_score": 0.95,
                },
            ],
            "vlm_candidate_anchor_raw_response": "{\"selected_candidate_id\":\"target_candidate_02\"}",
            "vlm_candidate_anchor_parse_error": "",
            "candidate_anchor_debug_image_path": str(capture_dir / "vlm_candidate_anchor_debug.png"),
            "full_scene_candidate_image_path": str(capture_dir / "vlm_candidate_anchor_debug.png"),
            "selected_candidate_id": "target_candidate_02",
            "selected_candidate_confidence": 0.88,
            "selected_candidate_target_match": True,
            "selected_candidate_center_xy": [310.0, 190.0],
            "selected_candidate_bbox_xyxy": [260, 140, 360, 240],
            "locked_target_center_xy": [310.0, 190.0],
            "locked_target_bbox_xyxy": [260, 140, 360, 240],
            "vlm_candidate_anchor_confidence": 0.88,
            "target_grounding_failed": None,
            "locked_target_source": "vlm_candidate_anchor",
            "capture_summary": {"top_frame_path": str(top_image_path), "top_frame_available": True},
        },
        raising=True,
    )

    baseline_summary, _, _ = so101_vlm_primitive_motion_module.run_so101_vlm_primitive_reach(
        instruction="Move to the sponge.",
        target_name="sponge",
        target_profile_name="blue_marked_sponge",
        selection_mode="vector_policy",
        primitive_source="leader_recorded",
        target_grounding_mode="profile_cv",
        dry_run=True,
        max_steps=1,
        log_dir=tmp_path,
    )
    candidate_summary, _, _ = so101_vlm_primitive_motion_module.run_so101_vlm_primitive_reach(
        instruction="Move to the yellow sponge.",
        target_name="yellow sponge",
        target_profile_name="blue_marked_sponge",
        selection_mode="vector_policy",
        primitive_source="leader_recorded",
        target_grounding_mode="vlm_candidate_anchor",
        target_search_roi="120,100,520,420",
        excluded_regions="0,0,100,480",
        dry_run=True,
        max_steps=1,
        log_dir=tmp_path,
    )

    assert candidate_summary["pre_primitive_name"] == baseline_summary["pre_primitive_name"] == "reach_start_pose_pen_v1"
    assert candidate_summary["primitive_source"] == baseline_summary["primitive_source"] == "leader_recorded"
    assert candidate_summary["primitive_vector_map_path"] == baseline_summary["primitive_vector_map_path"]
    assert candidate_summary["target_grounding_mode"] == "vlm_candidate_anchor"
    assert candidate_summary["target_profile_mode"] == "candidate_anchor_only"
    assert candidate_summary["target_search_roi"] == [120, 100, 520, 420]
    assert candidate_summary["excluded_regions"] == [[0, 0, 100, 480]]
    assert candidate_summary["candidate_anchor_debug_image_path"] == str(capture_dir / "vlm_candidate_anchor_debug.png")
    assert candidate_summary["full_scene_candidate_image_path"] == str(capture_dir / "vlm_candidate_anchor_debug.png")
    assert candidate_summary["selected_candidate_id"] == "target_candidate_02"
    assert candidate_summary["selected_candidate_confidence"] == 0.88
    assert candidate_summary["selected_candidate_target_match"] is True
    assert candidate_summary["selected_candidate_center_xy"] == [310.0, 190.0]
    assert candidate_summary["locked_target_center_xy"] == [310.0, 190.0]


def test_phase24_run_reach_vlm_candidate_anchor_blocks_on_target_match_false(tmp_path, monkeypatch):
    capture_dir = tmp_path / "captures"
    capture_dir.mkdir(parents=True, exist_ok=True)
    top_image_path = capture_dir / "top.png"
    Image.new("RGB", (640, 480), color=(80, 80, 80)).save(top_image_path)

    monkeypatch.setattr(
        so101_vlm_primitive_motion_module,
        "_run_vlm_candidate_anchor_grounding",
        lambda **kwargs: {
            "target_grounding_mode": "vlm_candidate_anchor",
            "target_search_roi": [100, 100, 540, 420],
            "excluded_regions": [],
            "candidate_ids": ["target_candidate_01"],
            "candidate_bboxes": [[220, 160, 300, 240]],
            "candidate_centers": [[260.0, 200.0]],
            "candidate_features": [],
            "vlm_candidate_anchor_raw_response": "{\"selected_candidate_id\":null,\"target_match\":false}",
            "vlm_candidate_anchor_parse_error": "",
            "selected_candidate_id": None,
            "selected_candidate_center_xy": None,
            "selected_candidate_bbox_xyxy": None,
            "target_grounding_failed": "candidate_anchor_target_match_false",
            "capture_summary": {"top_frame_path": str(top_image_path), "top_frame_available": True},
        },
        raising=True,
    )

    summary, _, _ = so101_vlm_primitive_motion_module.run_so101_vlm_primitive_reach(
        instruction="Move to the eraser.",
        target_name="white eraser",
        target_profile_name="blue_marked_sponge",
        selection_mode="vector_policy",
        target_grounding_mode="vlm_candidate_anchor",
        dry_run=True,
        max_steps=1,
        log_dir=tmp_path,
    )

    assert summary["executed"] is False
    assert summary["execution_block_reason"] == "target_grounding_failed"
    assert summary["target_grounding_failed"] == "candidate_anchor_target_match_false"


def test_phase24_vlm_candidate_anchor_low_confidence_keeps_selected_candidate_debug_info(tmp_path, monkeypatch):
    capture_dir = tmp_path / "captures"
    capture_dir.mkdir(parents=True, exist_ok=True)
    top_image_path = capture_dir / "top.png"
    Image.new("RGB", (640, 480), color=(120, 120, 120)).save(top_image_path)

    def fake_capture_multiview_frames(**kwargs):
        del kwargs
        return (
            {
                "camera_profile": "test_profile",
                "geometry_camera": "top",
                "enabled_camera_roles": ["top"],
                "camera_results": {
                    "top": {
                        "role": "top",
                        "image_path": str(top_image_path),
                        "metadata_path": str(capture_dir / "top.json"),
                        "source_type": "opencv",
                        "available": True,
                        "frame_width": 640,
                        "frame_height": 480,
                    }
                },
            },
            [],
        )

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "_capture_multiview_frames", fake_capture_multiview_frames, raising=True)
    monkeypatch.setattr(
        so101_vlm_primitive_motion_module,
        "_create_scene_observer_visual_inputs",
        lambda *args, **kwargs: {"cv_target_candidates": [], "vlm_candidate_image_path": str(capture_dir / "unused.png")},
        raising=True,
    )
    monkeypatch.setattr(
        so101_vlm_primitive_motion_module,
        "_generate_generic_object_proposals",
        lambda *args, **kwargs: (
            [
                {
                    "candidate_id": "target_candidate_01",
                    "bbox_xyxy": [178, 241, 211, 285],
                    "center_xy": [194.5, 263.0],
                    "area_px": 1452.0,
                    "aspect_ratio": 1.33,
                    "dominant_color": "blue",
                    "shape_type": "rectangular",
                    "elongated_score": 0.0,
                    "rectangular_score": 0.6,
                    "candidate_score": 0.6,
                    "candidate_color_candidates": [{"label": "blue", "score": 0.42}],
                    "color_confidence": 0.41,
                }
            ],
            [],
        ),
        raising=True,
    )
    monkeypatch.setattr(
        so101_vlm_primitive_motion_module,
        "_call_vlm_candidate_anchor_selector",
        lambda **kwargs: {
            "status": "success",
            "payload": {
                "message": {
                    "content": json.dumps(
                        {
                            "selected_candidate_id": "target_candidate_01",
                            "confidence": 0.2,
                            "target_match": True,
                            "selected_object_description": "blue marked sponge",
                            "reason": "uncertain",
                            "rejected_candidates": [],
                        }
                    )
                }
            },
        },
        raising=True,
    )

    result = so101_vlm_primitive_motion_module._run_vlm_candidate_anchor_grounding(
        instruction="Move to the blue marked sponge.",
        target_name="blue_marked_sponge",
        capture_dir=capture_dir,
        camera_role="overhead",
        camera_config=None,
        camera_index=None,
        camera_profile=None,
        camera_profiles_path=None,
        geometry_camera="top",
        vlm_backend="mock",
        vlm_config_path=None,
        ollama_endpoint=None,
        vlm_model=None,
        target_search_roi=None,
        excluded_regions=[],
        min_confidence=0.5,
    )

    assert result["target_grounding_failed"] == "candidate_anchor_target_match_false"
    assert result["selected_candidate_id"] == "target_candidate_01"
    assert result["selected_candidate_confidence"] == 0.2
    assert result["selected_candidate_target_match"] is False
    assert result["selected_candidate_bbox_xyxy"] == [178, 241, 211, 285]
    assert result["selected_candidate_center_xy"] == [194.5, 263.0]


def test_phase24_vlm_candidate_anchor_prompt_strips_color_words():
    prompt = so101_vlm_primitive_motion_module._build_vlm_candidate_anchor_prompt(
        task_instruction="Move to the sponge.",
        target_name="blue_marked_sponge",
        target_label="blue marked sponge",
        candidates=[
            {
                "candidate_id": "target_candidate_01",
                "bbox_xyxy": [100, 100, 160, 160],
                "center_xy": [130.0, 130.0],
                "area_px": 3600.0,
                "aspect_ratio": 1.0,
                "dominant_color": "blue",
                "shape_type": "rectangular",
                "elongated_score": 0.0,
                "rectangular_score": 0.9,
            }
        ],
    )

    assert "Requested target name:" not in prompt
    assert "Target object label:" not in prompt
    assert "blue marked sponge" not in prompt.lower()
    assert "Requested target object kind: sponge" in prompt
    assert "dominant_color" not in prompt
    assert "aspect_ratio" not in prompt
    assert "rectangular_score" not in prompt


def test_phase24_vlm_candidate_anchor_prompt_uses_minimal_candidate_fields():
    prompt = so101_vlm_primitive_motion_module._build_vlm_candidate_anchor_prompt(
        task_instruction="Move to the sponge.",
        target_name="blue_marked_sponge",
        target_label="blue marked sponge",
        candidates=[
            {
                "candidate_id": "target_candidate_01",
                "bbox_xyxy": [100, 100, 160, 160],
                "center_xy": [130.0, 130.0],
                "area_px": 3600.0,
                "aspect_ratio": 1.0,
                "dominant_color": "blue",
                "shape_type": "rectangular",
                "elongated_score": 0.0,
                "rectangular_score": 0.9,
                "proposal_generator": "adaptive_rect",
                "color_confidence": 0.8,
                "candidate_color_candidates": [{"label": "blue", "score": 0.9}],
            }
        ],
    )

    assert '"candidate_id": "target_candidate_01"' in prompt
    assert '"bbox_xyxy": [100, 100, 160, 160]' in prompt
    assert '"center_xy": [130.0, 130.0]' in prompt
    assert "proposal_generator" not in prompt
    assert "candidate_color_candidates" not in prompt


def test_phase24_select_top_candidates_for_vlm_limits_candidate_count():
    candidates = [
        {"candidate_id": f"target_candidate_{index:02d}", "candidate_score": float(index), "area_px": float(1000 - index)}
        for index in range(15)
    ]

    selected = so101_vlm_primitive_motion_module._select_top_candidates_for_vlm(
        candidates,
        max_candidates=10,
    )

    assert len(selected) == 10
    assert selected[0]["candidate_id"] == "target_candidate_14"
    assert selected[-1]["candidate_id"] == "target_candidate_05"


def test_phase24_grounding_dino_anchor_grounding_selects_detection(tmp_path, monkeypatch):
    capture_dir = tmp_path / "captures"
    capture_dir.mkdir(parents=True, exist_ok=True)
    top_image_path = capture_dir / "top.png"
    Image.new("RGB", (640, 480), color=(90, 90, 90)).save(top_image_path)

    def fake_capture_multiview_frames(**kwargs):
        del kwargs
        return (
            {
                "camera_profile": "test_profile",
                "geometry_camera": "top",
                "enabled_camera_roles": ["top"],
                "camera_results": {
                    "top": {
                        "role": "top",
                        "image_path": str(top_image_path),
                        "metadata_path": str(capture_dir / "top.json"),
                        "source_type": "opencv",
                        "available": True,
                        "frame_width": 640,
                        "frame_height": 480,
                    }
                },
            },
            [],
        )

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "_capture_multiview_frames", fake_capture_multiview_frames, raising=True)
    monkeypatch.setattr(
        so101_vlm_primitive_motion_module,
        "detect_grounding_dino_objects",
        lambda **kwargs: {
            "model_id": kwargs["model_id"],
            "device": "cpu",
            "labels": kwargs["labels"],
            "raw_detections": [
                {"label": "sponge", "score": 0.72, "box_xyxy": [150, 180, 230, 260], "center_xy": [190.0, 220.0]},
                {"label": "sponge", "score": 0.91, "box_xyxy": [260, 160, 340, 240], "center_xy": [300.0, 200.0]},
            ],
        },
        raising=True,
    )

    result = so101_vlm_primitive_motion_module._run_grounding_dino_anchor_grounding(
        instruction="Move to the sponge.",
        target_name="sponge",
        capture_dir=capture_dir,
        camera_role="overhead",
        camera_config=None,
        camera_index=None,
        camera_profile=None,
        camera_profiles_path=None,
        geometry_camera="top",
        target_search_roi=[200, 120, 420, 320],
        model_id="IDEA-Research/grounding-dino-tiny",
        box_threshold=0.25,
        text_threshold=0.2,
        device="auto",
        max_area_ratio=0.08,
        min_area_ratio=0.0001,
        edge_margin_px=3,
        max_detections=5,
        labels=None,
    )

    assert result["target_grounding_failed"] is None
    assert result["grounding_dino_selected_center_xy"] == [300.0, 200.0]
    assert result["grounding_dino_selected_box_xyxy"] == [260, 160, 340, 240]
    assert result["locked_target_center_xy"] == [300.0, 200.0]
    assert result["locked_target_source"] == "grounding_dino_anchor"
    assert result["grounding_dino_device"] == "cpu"
    assert result["grounding_dino_debug_image_path"] == str(capture_dir / "grounding_dino_anchor_debug.png")


def test_phase24_grounding_dino_anchor_grounding_blocks_when_no_detection_after_filter(tmp_path, monkeypatch):
    capture_dir = tmp_path / "captures"
    capture_dir.mkdir(parents=True, exist_ok=True)
    top_image_path = capture_dir / "top.png"
    Image.new("RGB", (640, 480), color=(90, 90, 90)).save(top_image_path)

    def fake_capture_multiview_frames(**kwargs):
        del kwargs
        return (
            {
                "camera_profile": "test_profile",
                "geometry_camera": "top",
                "enabled_camera_roles": ["top"],
                "camera_results": {
                    "top": {
                        "role": "top",
                        "image_path": str(top_image_path),
                        "metadata_path": str(capture_dir / "top.json"),
                        "source_type": "opencv",
                        "available": True,
                        "frame_width": 640,
                        "frame_height": 480,
                    }
                },
            },
            [],
        )

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "_capture_multiview_frames", fake_capture_multiview_frames, raising=True)
    monkeypatch.setattr(
        so101_vlm_primitive_motion_module,
        "detect_grounding_dino_objects",
        lambda **kwargs: {
            "model_id": kwargs["model_id"],
            "device": "cpu",
            "labels": kwargs["labels"],
            "raw_detections": [
                {"label": "sponge", "score": 0.7, "box_xyxy": [1, 1, 80, 80], "center_xy": [40.0, 40.0]},
            ],
        },
        raising=True,
    )

    result = so101_vlm_primitive_motion_module._run_grounding_dino_anchor_grounding(
        instruction="Move to the sponge.",
        target_name="sponge",
        capture_dir=capture_dir,
        camera_role="overhead",
        camera_config=None,
        camera_index=None,
        camera_profile=None,
        camera_profiles_path=None,
        geometry_camera="top",
        target_search_roi=[120, 70, 360, 380],
        model_id="IDEA-Research/grounding-dino-tiny",
        box_threshold=0.25,
        text_threshold=0.2,
        device="auto",
        max_area_ratio=0.08,
        min_area_ratio=0.0001,
        edge_margin_px=3,
        max_detections=5,
        labels=None,
    )

    assert result["target_grounding_failed"] == "grounding_dino_no_detection_after_filter"
    assert result["locked_target_center_xy"] is None
    assert result["grounding_dino_selected_detection"] is None


def test_phase24_run_reach_grounding_dino_anchor_keeps_motion_stack(tmp_path, monkeypatch):
    capture_dir = tmp_path / "captures"
    capture_dir.mkdir(parents=True, exist_ok=True)
    debug_image_path = capture_dir / "step_000_detection_debug.png"
    Image.new("RGB", (640, 480), color=(0, 0, 0)).save(debug_image_path)
    top_image_path = capture_dir / "step_000_top_original.png"
    Image.new("RGB", (640, 480), color=(50, 50, 50)).save(top_image_path)

    def fake_capture_multiview_frames(**kwargs):
        del kwargs
        return (
            {
                "camera_profile": "test_profile",
                "geometry_camera": "top",
                "enabled_camera_roles": ["top"],
                "camera_results": {
                    "top": {
                        "role": "top",
                        "image_path": str(top_image_path),
                        "metadata_path": str(capture_dir / "top.json"),
                        "source_type": "opencv",
                        "available": True,
                        "frame_width": 640,
                        "frame_height": 480,
                        "mean_brightness": 50.0,
                    }
                },
            },
            [],
        )

    def fake_load_live_grounding_summary(**kwargs):
        locked_target_state = kwargs.get("locked_target_state") or {}
        path = tmp_path / "grounding_summary.json"
        md_path = tmp_path / "grounding_summary.md"
        summary = {
            "camera_profile": "test_profile",
            "geometry_camera": "top",
            "enabled_camera_roles": ["top"],
            "original_image_path": str(top_image_path),
            "image_path": str(top_image_path),
            "capture_path": str(top_image_path),
            "top_frame_path": str(top_image_path),
            "top_frame_available": True,
            "top_source_type": "opencv",
            "top_frame_width": 640,
            "top_frame_height": 480,
            "top_camera_available": True,
            "detection_debug_image_path": str(debug_image_path),
            "vlm_candidate_image_path": str(debug_image_path),
            "target_profile_name": "blue_marked_sponge",
            "target_label": "blue marked sponge",
            "selected_gripper_marker_center_xy": [300.0, 210.0],
            "selected_gripper_marker_bbox_xyxy": [290, 200, 310, 220],
            "marker_lost_count": 0,
            "locked_target_center_xy": locked_target_state.get("locked_target_center_xy", [310.0, 190.0]),
            "locked_target_bbox_xyxy": locked_target_state.get("locked_target_bbox_xyxy", [260, 140, 360, 240]),
            "locked_target_source_phase": locked_target_state.get("locked_target_source_phase", "grounding_dino_anchor"),
            "locked_target_source_step": locked_target_state.get("locked_target_source_step", "grounding_dino_anchor"),
            "locked_target_confidence": locked_target_state.get("locked_target_confidence", 0.88),
            "locked_target_active": True,
            "image_width": 640,
            "image_height": 480,
            "pregrasp_dx_px": 0.0,
            "pregrasp_dy_px": 0.0,
            "selected_geometry_action": "stop",
            "geometry_action": "stop",
            "stop_reason": "vector_policy_stop",
            "inside_expanded_bbox": False,
            "center_stop_condition_met": False,
            "marker_passed_target_y": False,
            "vlm_called_this_step": False,
            "vlm_call_reason": "",
            "target_selection_source": "locked_target",
            "marker_selection_source": "opencv_tracking",
        }
        path.write_text(json.dumps(summary), encoding="utf-8")
        md_path.write_text("# grounding\n", encoding="utf-8")
        return summary, path, md_path

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "_capture_multiview_frames", fake_capture_multiview_frames, raising=True)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "_load_live_grounding_summary", fake_load_live_grounding_summary, raising=True)
    monkeypatch.setattr(
        so101_vlm_primitive_motion_module,
        "_run_vlm_candidate_anchor_grounding",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("vlm_candidate_anchor should not be called")),
        raising=True,
    )
    monkeypatch.setattr(
        so101_vlm_primitive_motion_module,
        "_run_vlm_grid_anchor_grounding",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("vlm_grid_anchor should not be called")),
        raising=True,
    )
    monkeypatch.setattr(
        so101_vlm_primitive_motion_module,
        "_run_vlm_coarse_to_fine_anchor_grounding",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("vlm_coarse_to_fine_anchor should not be called")),
        raising=True,
    )
    monkeypatch.setattr(
        so101_vlm_primitive_motion_module,
        "_run_grounding_dino_anchor_grounding",
        lambda **kwargs: {
            "target_grounding_mode": "grounding_dino_anchor",
            "target_search_roi": [120, 100, 520, 420],
            "grounding_dino_model_id": "IDEA-Research/grounding-dino-tiny",
            "grounding_dino_device": "cpu",
            "grounding_dino_labels": "yellow sponge.",
            "grounding_dino_box_threshold": 0.25,
            "grounding_dino_text_threshold": 0.2,
            "grounding_dino_raw_detections": [{"label": "yellow sponge", "score": 0.88, "box_xyxy": [260, 140, 360, 240], "center_xy": [310.0, 190.0]}],
            "grounding_dino_filtered_detections": [{"label": "yellow sponge", "score": 0.88, "box_xyxy": [260, 140, 360, 240], "center_xy": [310.0, 190.0], "area_ratio": 0.03, "rejection_reason": ""}],
            "grounding_dino_selected_detection": {"label": "yellow sponge", "score": 0.88, "box_xyxy": [260, 140, 360, 240], "center_xy": [310.0, 190.0]},
            "grounding_dino_selected_box_xyxy": [260, 140, 360, 240],
            "grounding_dino_selected_center_xy": [310.0, 190.0],
            "grounding_dino_selected_score": 0.88,
            "grounding_dino_debug_image_path": str(capture_dir / "grounding_dino_anchor_debug.png"),
            "locked_target_center_xy": [310.0, 190.0],
            "locked_target_bbox_xyxy": [260, 140, 360, 240],
            "locked_target_source": "grounding_dino_anchor",
            "target_grounding_failed": None,
            "capture_summary": {"top_frame_path": str(top_image_path), "top_frame_available": True},
        },
        raising=True,
    )

    baseline_summary, _, _ = so101_vlm_primitive_motion_module.run_so101_vlm_primitive_reach(
        instruction="Move to the sponge.",
        target_name="sponge",
        target_profile_name="blue_marked_sponge",
        selection_mode="vector_policy",
        primitive_source="leader_recorded",
        target_grounding_mode="profile_cv",
        dry_run=True,
        max_steps=1,
        log_dir=tmp_path,
    )
    dino_summary, _, _ = so101_vlm_primitive_motion_module.run_so101_vlm_primitive_reach(
        instruction="Move to the yellow sponge.",
        target_name="yellow sponge",
        target_profile_name="blue_marked_sponge",
        selection_mode="vector_policy",
        primitive_source="leader_recorded",
        target_grounding_mode="grounding_dino_anchor",
        target_search_roi="120,100,520,420",
        dry_run=True,
        max_steps=1,
        log_dir=tmp_path,
    )

    assert dino_summary["pre_primitive_name"] == baseline_summary["pre_primitive_name"] == "reach_start_pose_pen_v1"
    assert dino_summary["primitive_source"] == baseline_summary["primitive_source"] == "leader_recorded"
    assert dino_summary["primitive_vector_map_path"] == baseline_summary["primitive_vector_map_path"]
    assert dino_summary["target_grounding_mode"] == "grounding_dino_anchor"
    assert dino_summary["target_profile_mode"] == "grounding_dino_anchor_only"
    assert dino_summary["grounding_dino_selected_center_xy"] == [310.0, 190.0]
    assert dino_summary["locked_target_center_xy"] == [310.0, 190.0]


def test_phase24_pen_detector_rejects_edge_touching_candidate(tmp_path):
    image_path = tmp_path / "edge_reject.png"
    image = Image.new("RGB", (320, 180), color=(210, 190, 160))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 140, 25), fill=(240, 240, 240))
    draw.rectangle((90, 0, 140, 25), fill=(40, 90, 220))
    draw.rectangle((150, 50, 185, 110), fill=(255, 120, 180))
    image.save(image_path)

    geometry = so101_vlm_primitive_motion_module._detect_pen_and_gripper_marker_geometry_from_image(image_path)

    assert geometry["pen"]["visible"] is False
    assert "touches the image edge" in geometry["pen"]["reason"]
    assert geometry["cv_pen_candidates"] == []
    assert len(geometry["cv_gripper_marker_candidates"]) == 1
    assert geometry["num_pen_blue_mask_pixels"] > 0
    assert geometry["num_marker_mask_pixels"] > 0
    assert geometry["pregrasp_geometry_candidate"] is False


def test_phase24_gripper_marker_rejects_overlap_with_pen(tmp_path, monkeypatch):
    image_path = tmp_path / "overlap_reject.png"
    image = Image.new("RGB", (320, 180), color=(210, 190, 160))
    image.save(image_path)

    candidate_batches = [
        [
            {
                "visible": True,
                "center_xy": [120.0, 110.0],
                "bbox_xyxy": [70, 100, 210, 120],
                "area_px": 2800.0,
                "width_px": 140,
                "height_px": 20,
                "aspect_ratio": 7.0,
                "reason": "",
            }
        ],
        [
            {
                "visible": True,
                "center_xy": [150.0, 112.0],
                "bbox_xyxy": [130, 95, 170, 135],
                "area_px": 1600.0,
                "width_px": 40,
                "height_px": 40,
                "aspect_ratio": 1.0,
                "reason": "",
            }
        ],
    ]

    def fake_extract_mask_candidates(mask):
        del mask
        return candidate_batches.pop(0)

    monkeypatch.setattr(
        so101_vlm_primitive_motion_module,
        "_extract_mask_candidates",
        fake_extract_mask_candidates,
    )

    geometry = so101_vlm_primitive_motion_module._detect_pen_and_gripper_marker_geometry_from_image(image_path)

    assert len(geometry["cv_pen_candidates"]) == 1
    assert geometry["gripper_marker"]["visible"] is False
    assert "overlap" in geometry["gripper_marker"]["reason"].lower()
    assert geometry["pregrasp_geometry_candidate"] is False


def test_phase24b_leader_recorded_primitive_record_and_replay(tmp_path, monkeypatch):
    assert Path("scripts/record_so101_leader_primitive.py").exists()
    assert "leader-recorded primitive" in Path("results/so101_lab/vlm/README.md").read_text(encoding="utf-8")

    class FakeLeader:
        def __init__(self, config):
            self.config = config
            self.is_connected = False
            self._states = [
                {
                    "shoulder_pan.pos": 100.0,
                    "shoulder_lift.pos": 90.0,
                    "elbow_flex.pos": 80.0,
                    "wrist_flex.pos": 70.0,
                    "wrist_roll.pos": 60.0,
                    "gripper.pos": 30.0,
                },
                {
                    "shoulder_pan.pos": 90.0,
                    "shoulder_lift.pos": 90.0,
                    "elbow_flex.pos": 80.0,
                    "wrist_flex.pos": 70.0,
                    "wrist_roll.pos": 60.0,
                    "gripper.pos": 30.0,
                },
            ]
            self._index = 0

        def connect(self, calibrate=False):
            del calibrate
            self.is_connected = True

        def disconnect(self):
            self.is_connected = False

        def get_action(self):
            state = self._states[min(self._index, len(self._states) - 1)]
            self._index += 1
            return dict(state)

    class FakeFollower:
        def __init__(self):
            self.is_connected = False
            self.state = {
                "shoulder_pan.pos": 100.0,
                "shoulder_lift.pos": 90.0,
                "elbow_flex.pos": 80.0,
                "wrist_flex.pos": 70.0,
                "wrist_roll.pos": 60.0,
                "gripper.pos": 30.0,
            }
            self.sent_actions = []

        def connect(self, calibrate=False):
            del calibrate
            self.is_connected = True

        def disconnect(self):
            self.is_connected = False

        def get_observation(self):
            return dict(self.state)

        def send_action(self, action):
            self.sent_actions.append(dict(action))
            self.state.update(action)
            return dict(self.state)

    class FakeExecutor:
        def __init__(self, *args, **kwargs):
            del args, kwargs
            self.robot = FakeFollower()

        def ensure_connected(self):
            self.robot.connect()
            return self.robot

        def disconnect(self):
            self.robot.disconnect()

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "make_teleoperator_from_config", lambda config: FakeLeader(config))
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "LeRobotSOARMExecutor", FakeExecutor)
    monkeypatch.setattr(so101_vlm_primitive_motion_module.time, "sleep", lambda *_args, **_kwargs: None)

    output_path = tmp_path / "leader_recorded_primitives.json"
    record_summary, record_summary_path, record_markdown_path = so101_vlm_primitive_motion_module.record_leader_recorded_primitive(
        primitive_name="move_left_small",
        leader_port="/dev/cu.leader",
        follower_port="/dev/cu.follower",
        record_seconds=0.2,
        output_path=output_path,
        sample_hz=5.0,
        settle_s=0.25,
        human_note="Recorded from leader arm.",
    )
    assert record_summary_path.exists()
    assert record_markdown_path.exists()
    assert record_summary["source"] == "leader_recorded"
    assert record_summary["primitive_name"] == "move_left_small"
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["version"] == "v1_leader_recorded_delta"
    assert payload["primitives"]["move_left_small"]["source"] == "leader_recorded"
    assert payload["primitives"]["move_left_small"]["deltas"] == [{"motor": "shoulder_pan", "delta": -10.0}]
    assert payload["primitives"]["move_left_small"]["enabled"] is True

    loaded = so101_vlm_primitive_motion_module.load_primitive_motor_presets(output_path)
    assert loaded["presets"]["move_left_small"]["deltas"] == [{"motor": "shoulder_pan", "delta": -10.0}]

    overwrite_payload = json.loads(output_path.read_text(encoding="utf-8"))
    overwrite_payload["primitives"]["move_forward_small"] = {
        "enabled": True,
        "source": "leader_recorded",
        "execution_mode": "relative_delta",
        "record_mode": "start_end_delta",
        "record_seconds": 0.2,
        "sample_hz": 5.0,
        "repeat": 1,
        "settle_s": 0.0,
        "start_state": {"shoulder_pan": 100.0, "shoulder_lift": 90.0, "elbow_flex": 80.0, "wrist_flex": 70.0, "wrist_roll": 60.0, "gripper": 30.0},
        "end_state": {"shoulder_pan": 100.0, "shoulder_lift": 114.6, "elbow_flex": 69.3, "wrist_flex": 70.0, "wrist_roll": 60.0, "gripper": 30.0},
        "leader_start_state": {"shoulder_pan": 100.0, "shoulder_lift": 90.0, "elbow_flex": 80.0, "wrist_flex": 70.0, "wrist_roll": 60.0, "gripper": 30.0},
        "leader_end_state": {"shoulder_pan": 100.0, "shoulder_lift": 114.6, "elbow_flex": 69.3, "wrist_flex": 70.0, "wrist_roll": 60.0, "gripper": 30.0},
        "follower_start_state": {"shoulder_pan": 100.0, "shoulder_lift": 90.0, "elbow_flex": 80.0, "wrist_flex": 70.0, "wrist_roll": 60.0, "gripper": 30.0},
        "follower_end_state": {"shoulder_pan": 100.0, "shoulder_lift": 114.6, "elbow_flex": 69.3, "wrist_flex": 70.0, "wrist_roll": 60.0, "gripper": 30.0},
        "deltas": [],
        "human_note": "broken move_forward_small",
        "recorded_at": "2026-06-23T00:00:00",
        "sample_count": 2,
    }
    overwrite_path = tmp_path / "broken_move_forward_small.json"
    overwrite_path.write_text(json.dumps(overwrite_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    with pytest.raises(ValueError, match="non-empty `deltas` list"):
        so101_vlm_primitive_motion_module.load_primitive_motor_presets(overwrite_path)

    calibration_payload = json.loads(output_path.read_text(encoding="utf-8"))
    calibration_payload["primitives"]["move_forward_small"] = {
        "enabled": True,
        "source": "leader_recorded",
        "execution_mode": "relative_delta",
        "record_mode": "start_end_delta",
        "record_seconds": 0.2,
        "sample_hz": 5.0,
        "repeat": 1,
        "settle_s": 0.0,
        "start_state": {"shoulder_pan": 100.0, "shoulder_lift": 90.0, "elbow_flex": 80.0, "wrist_flex": 70.0, "wrist_roll": 60.0, "gripper": 30.0},
        "end_state": {"shoulder_pan": 100.0, "shoulder_lift": 114.6, "elbow_flex": 69.3, "wrist_flex": 70.0, "wrist_roll": 60.0, "gripper": 30.0},
        "leader_start_state": {"shoulder_pan": 100.0, "shoulder_lift": 90.0, "elbow_flex": 80.0, "wrist_flex": 70.0, "wrist_roll": 60.0, "gripper": 30.0},
        "leader_end_state": {"shoulder_pan": 100.0, "shoulder_lift": 114.6, "elbow_flex": 69.3, "wrist_flex": 70.0, "wrist_roll": 60.0, "gripper": 30.0},
        "follower_start_state": {"shoulder_pan": 100.0, "shoulder_lift": 90.0, "elbow_flex": 80.0, "wrist_flex": 70.0, "wrist_roll": 60.0, "gripper": 30.0},
        "follower_end_state": {"shoulder_pan": 100.0, "shoulder_lift": 114.6, "elbow_flex": 69.3, "wrist_flex": 70.0, "wrist_roll": 60.0, "gripper": 30.0},
        "deltas": [],
        "human_note": "broken relative delta",
        "recorded_at": "2026-06-23T00:00:00",
        "sample_count": 2,
    }
    calibration_payload["primitives"]["reach_start_pose"] = {
        "enabled": True,
        "source": "leader_recorded",
        "execution_mode": "absolute_pose",
        "record_mode": "start_end_pose",
        "record_seconds": 0.2,
        "sample_hz": 5.0,
        "repeat": 1,
        "settle_s": 0.0,
        "start_state": {"shoulder_pan": 100.0, "shoulder_lift": 90.0, "elbow_flex": 80.0, "wrist_flex": 70.0, "wrist_roll": 60.0, "gripper": 30.0},
        "end_state": {"shoulder_pan": 111.0, "shoulder_lift": 99.0, "elbow_flex": 50.0, "wrist_flex": 77.0, "wrist_roll": 66.0, "gripper": 35.0},
        "target_state": {"shoulder_pan": 111.0, "shoulder_lift": 99.0, "elbow_flex": 50.0, "wrist_flex": 77.0, "wrist_roll": 66.0, "gripper": 35.0},
        "leader_start_state": {"shoulder_pan": 100.0, "shoulder_lift": 90.0, "elbow_flex": 80.0, "wrist_flex": 70.0, "wrist_roll": 60.0, "gripper": 30.0},
        "leader_end_state": {"shoulder_pan": 111.0, "shoulder_lift": 99.0, "elbow_flex": 50.0, "wrist_flex": 77.0, "wrist_roll": 66.0, "gripper": 35.0},
        "follower_start_state": {"shoulder_pan": 100.0, "shoulder_lift": 90.0, "elbow_flex": 80.0, "wrist_flex": 70.0, "wrist_roll": 60.0, "gripper": 30.0},
        "follower_end_state": {"shoulder_pan": 111.0, "shoulder_lift": 99.0, "elbow_flex": 50.0, "wrist_flex": 77.0, "wrist_roll": 66.0, "gripper": 35.0},
        "deltas": [],
        "human_note": "absolute pose calibration",
        "recorded_at": "2026-06-23T00:00:00",
        "sample_count": 2,
    }
    calibration_path = tmp_path / "calibration_broken_catalog.json"
    calibration_path.write_text(json.dumps(calibration_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    with pytest.raises(ValueError, match="non-empty `deltas` list"):
        so101_vlm_primitive_motion_module.load_primitive_motor_presets(calibration_path)

    calibration_loaded = so101_vlm_primitive_motion_module.load_primitive_motor_presets(
        calibration_path,
        validate_only_primitives={"reach_start_pose"},
    )
    assert calibration_loaded["presets"]["reach_start_pose"]["execution_mode"] == "absolute_pose"
    assert calibration_loaded["presets"]["reach_start_pose"]["target_state"]["elbow_flex"] == 50.0

    overwrite_summary, overwrite_summary_path, overwrite_markdown_path = so101_vlm_primitive_motion_module.record_leader_recorded_primitive(
        primitive_name="move_forward_small",
        leader_port="/dev/cu.leader",
        follower_port="/dev/cu.follower",
        record_seconds=0.2,
        output_path=overwrite_path,
        sample_hz=5.0,
        settle_s=0.25,
        human_note="Overwrite broken move_forward_small.",
    )
    assert overwrite_summary_path.exists()
    assert overwrite_markdown_path.exists()
    assert overwrite_summary["primitive_name"] == "move_forward_small"
    overwritten_payload = json.loads(overwrite_path.read_text(encoding="utf-8"))
    assert overwritten_payload["primitives"]["move_forward_small"]["deltas"]
    assert overwritten_payload["primitives"]["move_left_small"]["deltas"] == [{"motor": "shoulder_pan", "delta": -10.0}]
    overwritten_loaded = so101_vlm_primitive_motion_module.load_primitive_motor_presets(overwrite_path)
    assert overwritten_loaded["presets"]["move_forward_small"]["deltas"]
    assert overwritten_loaded["presets"]["move_left_small"]["deltas"] == [{"motor": "shoulder_pan", "delta": -10.0}]

    combo_payload = json.loads(output_path.read_text(encoding="utf-8"))
    combo_payload["primitives"]["reach_start_pose"] = {
        "enabled": True,
        "source": "leader_recorded",
        "execution_mode": "absolute_pose",
        "record_mode": "start_end_pose",
        "absolute_pose_source": "leader",
        "record_seconds": 0.2,
        "sample_hz": 5.0,
        "repeat": 1,
        "settle_s": 0.0,
        "start_state": {"shoulder_pan": 100.0, "shoulder_lift": 90.0, "elbow_flex": 80.0, "wrist_flex": 70.0, "wrist_roll": 60.0, "gripper": 30.0},
        "end_state": {"shoulder_pan": 111.0, "shoulder_lift": 99.0, "elbow_flex": 50.0, "wrist_flex": 77.0, "wrist_roll": 66.0, "gripper": 35.0},
        "target_state": {"shoulder_pan": 111.0, "shoulder_lift": 99.0, "elbow_flex": 50.0, "wrist_flex": 77.0, "wrist_roll": 66.0, "gripper": 35.0},
        "leader_start_state": {"shoulder_pan": 100.0, "shoulder_lift": 90.0, "elbow_flex": 80.0, "wrist_flex": 70.0, "wrist_roll": 60.0, "gripper": 30.0},
        "leader_end_state": {"shoulder_pan": 111.0, "shoulder_lift": 99.0, "elbow_flex": 50.0, "wrist_flex": 77.0, "wrist_roll": 66.0, "gripper": 35.0},
        "follower_start_state": {"shoulder_pan": 100.0, "shoulder_lift": 90.0, "elbow_flex": 80.0, "wrist_flex": 70.0, "wrist_roll": 60.0, "gripper": 30.0},
        "follower_end_state": {"shoulder_pan": 111.0, "shoulder_lift": 99.0, "elbow_flex": 50.0, "wrist_flex": 77.0, "wrist_roll": 66.0, "gripper": 35.0},
        "deltas": [],
        "human_note": "calibration pre pose",
        "recorded_at": "2026-06-23T00:00:00",
        "sample_count": 2,
    }
    combo_payload["primitives"]["move_forward_small"] = {
        "enabled": True,
        "source": "leader_recorded",
        "execution_mode": "relative_delta",
        "record_mode": "start_end_delta",
        "record_seconds": 0.2,
        "sample_hz": 5.0,
        "repeat": 1,
        "settle_s": 0.0,
        "start_state": {"shoulder_pan": 100.0, "shoulder_lift": 90.0, "elbow_flex": 80.0, "wrist_flex": 70.0, "wrist_roll": 60.0, "gripper": 30.0},
        "end_state": {"shoulder_pan": 100.0, "shoulder_lift": 114.6, "elbow_flex": 69.3, "wrist_flex": 70.0, "wrist_roll": 60.0, "gripper": 30.0},
        "leader_start_state": {"shoulder_pan": 100.0, "shoulder_lift": 90.0, "elbow_flex": 80.0, "wrist_flex": 70.0, "wrist_roll": 60.0, "gripper": 30.0},
        "leader_end_state": {"shoulder_pan": 100.0, "shoulder_lift": 114.6, "elbow_flex": 69.3, "wrist_flex": 70.0, "wrist_roll": 60.0, "gripper": 30.0},
        "follower_start_state": {"shoulder_pan": 100.0, "shoulder_lift": 90.0, "elbow_flex": 80.0, "wrist_flex": 70.0, "wrist_roll": 60.0, "gripper": 30.0},
        "follower_end_state": {"shoulder_pan": 100.0, "shoulder_lift": 114.6, "elbow_flex": 69.3, "wrist_flex": 70.0, "wrist_roll": 60.0, "gripper": 30.0},
        "deltas": [
            {"motor": "shoulder_lift", "delta": 24.6},
            {"motor": "elbow_flex", "delta": -10.7},
        ],
        "human_note": "calibration move",
        "recorded_at": "2026-06-23T00:00:00",
        "sample_count": 2,
    }
    combo_path = tmp_path / "calibration_combo.json"
    combo_path.write_text(json.dumps(combo_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    calibration_clock = {"value": 0.0}

    def fake_calibration_perf_counter():
        calibration_clock["value"] += 0.07
        return calibration_clock["value"]

    monkeypatch.setattr(so101_vlm_primitive_motion_module.time, "perf_counter", fake_calibration_perf_counter)
    monkeypatch.setattr(so101_vlm_primitive_motion_module.time, "sleep", lambda *_args, **_kwargs: None)
    calibration_combo_summary, _, _ = run_so101_vlm_primitive_reach_module.run_so101_vlm_primitive_reach(
        instruction="penを取って",
        target_name="pen",
        max_steps=5,
        confidence_threshold=0.6,
        primitive_source="leader_recorded",
        leader_primitive_path=combo_path,
        calibration_mode=True,
        pre_primitive="reach_start_pose",
        force_primitive="move_forward_small",
        relative_delta_duration_s=0.18,
        relative_delta_control_hz=20.0,
        absolute_pose_duration_s=0.18,
        absolute_pose_hold_s=0.12,
        dry_run=False,
        i_understand_this_will_move_robot=True,
        log_dir=tmp_path / "primitive_reach_calibration_combo",
    )
    calibration_combo_metadata = json.loads((Path(calibration_combo_summary["run_dir"]) / "metadata.json").read_text(encoding="utf-8"))
    assert calibration_combo_summary["calibration_mode"] is True
    assert calibration_combo_summary["pre_primitive"] == "reach_start_pose"
    assert calibration_combo_summary["main_primitive"] == "move_forward_small"
    assert calibration_combo_summary["force_primitive_repeat"] == 1
    assert calibration_combo_summary["pre_primitive_execution_mode"] == "absolute_pose"
    assert calibration_combo_summary["main_primitive_execution_mode"] == "relative_delta"
    assert calibration_combo_summary["relative_delta_duration_s"] == 0.18
    assert calibration_combo_summary["relative_delta_control_hz"] == 20.0
    assert calibration_combo_summary["relative_delta_send_action_count"] > 1
    assert calibration_combo_summary["relative_delta_first_action_sent_at"] is not None
    assert calibration_combo_summary["relative_delta_last_action_sent_at"] is not None
    assert calibration_combo_summary["current_state_before_relative"]
    assert calibration_combo_summary["current_state_after_relative"]
    assert calibration_combo_summary["abs_error_after_relative"]
    assert calibration_combo_summary["locked_motors"] == ["wrist_flex", "wrist_roll", "gripper"]
    assert calibration_combo_summary["lock_source_primitive"] == "reach_start_pose"
    assert calibration_combo_summary["lock_applied"] is True
    assert calibration_combo_summary["lock_skipped_reason"] == ""
    assert calibration_combo_summary["pre_primitive_target_state"]["shoulder_pan.pos"] == 111.0
    assert calibration_combo_summary["pre_primitive_abs_error_after"]
    assert calibration_combo_summary["main_primitive_action_before_lock"]["wrist_flex.pos"] == 77.0
    assert calibration_combo_summary["main_primitive_action_before_lock"]["wrist_roll.pos"] == 66.0
    assert calibration_combo_summary["main_primitive_action_before_lock"]["gripper.pos"] == 35.0
    assert calibration_combo_summary["main_primitive_action_after_lock"]["wrist_flex.pos"] == 77.0
    assert calibration_combo_summary["main_primitive_action_after_lock"]["wrist_roll.pos"] == 66.0
    assert calibration_combo_summary["main_primitive_action_after_lock"]["gripper.pos"] == 35.0
    assert calibration_combo_summary["main_primitive_action_to_send"]["shoulder_lift.pos"] == 123.6
    assert calibration_combo_summary["main_primitive_abs_error_after"]
    assert calibration_combo_summary["repeated_primitive_sequence"] == ["move_forward_small"]
    assert len(calibration_combo_summary["repeated_primitive_states_before"]) == 1
    assert len(calibration_combo_summary["repeated_primitive_states_after"]) == 1

    calibration_repeat_clock = {"value": 0.0}

    def fake_calibration_repeat_perf_counter():
        calibration_repeat_clock["value"] += 0.07
        return calibration_repeat_clock["value"]

    monkeypatch.setattr(so101_vlm_primitive_motion_module.time, "perf_counter", fake_calibration_repeat_perf_counter)
    monkeypatch.setattr(so101_vlm_primitive_motion_module.time, "sleep", lambda *_args, **_kwargs: None)
    calibration_repeat_summary, _, _ = run_so101_vlm_primitive_reach_module.run_so101_vlm_primitive_reach(
        instruction="penを取って",
        target_name="pen",
        max_steps=10,
        confidence_threshold=0.6,
        primitive_source="leader_recorded",
        leader_primitive_path=combo_path,
        calibration_mode=True,
        pre_primitive="reach_start_pose",
        force_primitive="move_forward_small",
        force_primitive_repeat=3,
        relative_delta_duration_s=0.18,
        relative_delta_control_hz=20.0,
        absolute_pose_duration_s=0.18,
        absolute_pose_hold_s=0.12,
        dry_run=False,
        i_understand_this_will_move_robot=True,
        log_dir=tmp_path / "primitive_reach_calibration_repeat3",
    )
    calibration_repeat_metadata = json.loads((Path(calibration_repeat_summary["run_dir"]) / "metadata.json").read_text(encoding="utf-8"))
    def _state_dict(state_snapshot):
        return dict(zip(state_snapshot["state_keys"], state_snapshot["state_values"], strict=True))

    assert calibration_repeat_summary["force_primitive_repeat"] == 3
    assert calibration_repeat_summary["steps_executed"] == 4
    assert calibration_repeat_summary["primitive_sequence"] == [
        "reach_start_pose",
        "move_forward_small",
        "move_forward_small",
        "move_forward_small",
    ]
    assert calibration_repeat_summary["repeated_primitive_sequence"] == [
        "move_forward_small",
        "move_forward_small",
        "move_forward_small",
    ]
    assert len(calibration_repeat_summary["repeated_primitive_states_before"]) == 3
    assert len(calibration_repeat_summary["repeated_primitive_states_after"]) == 3
    assert _state_dict(calibration_repeat_summary["repeated_primitive_states_before"][0])["shoulder_lift.pos"] == 99.0
    assert _state_dict(calibration_repeat_summary["repeated_primitive_states_after"][0])["shoulder_lift.pos"] == 123.6
    assert _state_dict(calibration_repeat_summary["repeated_primitive_states_before"][1])["shoulder_lift.pos"] == 123.6
    assert _state_dict(calibration_repeat_summary["repeated_primitive_states_after"][2])["shoulder_lift.pos"] == pytest.approx(172.8)
    assert calibration_repeat_summary["main_primitive_action_to_send"]["shoulder_lift.pos"] == pytest.approx(172.8)
    assert calibration_repeat_summary["main_primitive_action_to_send"]["elbow_flex.pos"] == pytest.approx(17.9)

    lock_robot = FakeFollower()
    lock_robot.state.update(
        {
            "wrist_flex.pos": 70.0,
            "wrist_roll.pos": 60.0,
            "gripper.pos": 30.0,
        }
    )
    lock_preset = {
        "enabled": True,
        "repeat": 1,
        "settle_s": 0.0,
        "deltas": [
            {"motor": "shoulder_lift", "delta": 24.6},
            {"motor": "elbow_flex", "delta": -10.7},
        ],
        "human_note": "lock check",
    }
    lock_result = so101_vlm_primitive_motion_module.execute_primitive_preset_motion(
        lock_robot,
        "move_forward_small",
        lock_preset,
        lock_source_target_state={
            "wrist_flex.pos": 77.0,
            "wrist_roll.pos": 66.0,
            "gripper.pos": 35.0,
        },
        locked_motors=["wrist_flex", "wrist_roll", "gripper"],
    )
    assert lock_result["action_before_lock"]["wrist_flex.pos"] == 70.0
    assert lock_result["action_after_lock"]["wrist_flex.pos"] == 77.0
    assert lock_result["action_after_lock"]["wrist_roll.pos"] == 66.0
    assert lock_result["action_after_lock"]["gripper.pos"] == 35.0
    assert lock_result["lock_applied"] is True

    calibration_lock_disabled_summary, _, _ = run_so101_vlm_primitive_reach_module.run_so101_vlm_primitive_reach(
        instruction="penを取って",
        target_name="pen",
        max_steps=5,
        confidence_threshold=0.6,
        primitive_source="leader_recorded",
        leader_primitive_path=combo_path,
        calibration_mode=True,
        pre_primitive="reach_start_pose",
        force_primitive="move_forward_small",
        relative_delta_duration_s=0.18,
        relative_delta_control_hz=20.0,
        absolute_pose_duration_s=0.18,
        absolute_pose_hold_s=0.12,
        lock_pre_primitive_motors="",
        dry_run=False,
        i_understand_this_will_move_robot=True,
        log_dir=tmp_path / "primitive_reach_calibration_combo_lock_disabled",
    )
    assert calibration_lock_disabled_summary["lock_applied"] is False
    assert calibration_lock_disabled_summary["lock_skipped_reason"] == "disabled_by_cli"
    assert calibration_lock_disabled_summary["main_primitive_action_before_lock"]["wrist_flex.pos"] == 77.0
    assert calibration_lock_disabled_summary["main_primitive_action_after_lock"]["wrist_flex.pos"] == 77.0

    grasp_payload = json.loads(combo_path.read_text(encoding="utf-8"))
    grasp_payload["primitives"]["open_gripper"] = {
        "enabled": True,
        "source": "leader_recorded",
        "execution_mode": "relative_delta",
        "record_mode": "start_end_delta",
        "record_seconds": 0.2,
        "sample_hz": 5.0,
        "repeat": 1,
        "settle_s": 0.0,
        "deltas": [{"motor": "gripper", "delta": 2.0}],
        "human_note": "open gripper",
        "recorded_at": "2026-06-23T00:00:00",
        "sample_count": 2,
    }
    grasp_payload["primitives"]["wrist_down_small"] = {
        "enabled": True,
        "source": "leader_recorded",
        "execution_mode": "relative_delta",
        "record_mode": "start_end_delta",
        "record_seconds": 0.2,
        "sample_hz": 5.0,
        "repeat": 1,
        "settle_s": 0.0,
        "deltas": [{"motor": "wrist_flex", "delta": -8.0}],
        "human_note": "wrist down",
        "recorded_at": "2026-06-23T00:00:00",
        "sample_count": 2,
    }
    grasp_payload["primitives"]["close_gripper"] = {
        "enabled": True,
        "source": "leader_recorded",
        "execution_mode": "relative_delta",
        "record_mode": "start_end_delta",
        "record_seconds": 0.2,
        "sample_hz": 5.0,
        "repeat": 1,
        "settle_s": 0.0,
        "deltas": [{"motor": "gripper", "delta": -6.0}],
        "human_note": "close gripper",
        "recorded_at": "2026-06-23T00:00:00",
        "sample_count": 2,
    }
    grasp_payload["primitives"]["lift_after_grasp_small"] = {
        "enabled": True,
        "source": "leader_recorded",
        "execution_mode": "relative_delta",
        "record_mode": "start_end_delta",
        "record_seconds": 0.2,
        "sample_hz": 5.0,
        "repeat": 1,
        "settle_s": 0.0,
        "deltas": [{"motor": "shoulder_lift", "delta": -6.0}],
        "human_note": "lift after grasp",
        "recorded_at": "2026-06-23T00:00:00",
        "sample_count": 2,
    }
    grasp_path = tmp_path / "grasp_catalog.json"
    grasp_path.write_text(json.dumps(grasp_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    grasp_grounding_path = tmp_path / "grounding_grasp" / "summary.json"
    grasp_grounding_path.parent.mkdir(parents=True, exist_ok=True)
    grasp_grounding_md = tmp_path / "grounding_grasp" / "summary.md"
    grasp_grounding_payload = {
        "phase": "grounded_dry_run",
        "instruction": "pick up the pen and grasp it",
        "requested_target_name": "pen",
        "raw_target_name": "pen",
        "normalized_target_name": "pen",
        "target_name_match": True,
        "instruction_target_match": True,
        "instruction_target_expected": "pen",
        "target_visible": True,
        "confidence": 0.92,
        "target_location": "center",
        "target_grid": {"x": 0.0, "y": 0.0, "x_label": "center", "y_label": "center"},
        "max_steps": 6,
        "confidence_threshold": 0.6,
        "steps_evaluated": 2,
        "final_selected_primitive": "centered_candidate",
        "primitive_sequence": ["move_forward_small", "centered_candidate"],
        "target_reached_candidate": True,
        "completed": False,
        "dry_run": False,
        "executed": False,
    }
    grasp_grounding_path.write_text(json.dumps(grasp_grounding_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    grasp_grounding_md.write_text("# grounding\n", encoding="utf-8")

    def fake_grasp_grounding(*args, **kwargs):
        del args, kwargs
        return grasp_grounding_payload, grasp_grounding_path, grasp_grounding_md

    class FakeExecutorGrasp:
        def __init__(self, *args, **kwargs):
            del args, kwargs
            self.robot = FakeFollower()

        def ensure_connected(self):
            self.robot.connect()
            return self.robot

        def disconnect(self):
            self.robot.disconnect()

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "run_so101_vlm_grounded_dry_run", fake_grasp_grounding)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "LeRobotSOARMExecutor", FakeExecutorGrasp)
    grasp_summary, _, _ = run_so101_vlm_primitive_reach_module.run_so101_vlm_primitive_reach(
        instruction="pick up the pen and grasp it",
        target_name="pen",
        max_steps=6,
        confidence_threshold=0.6,
        primitive_source="leader_recorded",
        leader_primitive_path=grasp_path,
        dry_run=False,
        i_understand_this_will_move_robot=True,
        lock_pre_primitive_motors="",
        log_dir=tmp_path / "primitive_reach_grasp_followup",
    )
    assert grasp_summary["target_reached_candidate"] is True
    assert grasp_summary["grasp_attempted"] is True
    assert grasp_summary["completed"] is True
    assert grasp_summary["steps_executed"] == 5
    assert grasp_summary["primitive_sequence"][1] == "centered_candidate"
    assert grasp_summary["primitive_sequence"][-1] == "lift_after_grasp_small"

    repeat_robot = FakeFollower()
    repeat_preset = {
        "enabled": True,
        "repeat": 2,
        "settle_s": 0.0,
        "deltas": [{"motor": "shoulder_pan", "delta": -10.0}],
        "human_note": "repeat check",
    }
    repeat_result = so101_vlm_primitive_motion_module.execute_primitive_preset_motion(
        repeat_robot,
        "move_left_small",
        repeat_preset,
    )
    assert repeat_result["execution_mode"] == "relative_delta"
    assert repeat_robot.sent_actions[0]["shoulder_pan.pos"] == 90.0
    assert repeat_robot.sent_actions[1]["shoulder_pan.pos"] == 80.0
    assert repeat_result["command_sequence"][0]["shoulder_pan.pos"] == 90.0
    assert repeat_result["command_sequence"][1]["shoulder_pan.pos"] == 80.0
    assert repeat_result["target_state"]["shoulder_pan.pos"] == 80.0
    assert so101_vlm_primitive_motion_module._primitive_execution_mode("reach_object_pose") == "absolute_pose"
    assert so101_vlm_primitive_motion_module._filter_reach_primitive_deltas(
        "reach_object_pose",
        [{"motor": "gripper", "delta": -1.0}],
    )["enabled"] is False

    filter_payload = json.loads(output_path.read_text(encoding="utf-8"))
    filter_payload["primitives"]["move_forward_small"] = {
        "enabled": True,
        "source": "leader_recorded",
        "execution_mode": "relative_delta",
        "record_mode": "start_end_delta",
        "record_seconds": 0.2,
        "sample_hz": 5.0,
        "repeat": 1,
        "settle_s": 0.0,
        "start_state": {"shoulder_pan": 100.0, "shoulder_lift": 90.0, "elbow_flex": 80.0, "wrist_flex": 70.0, "wrist_roll": 60.0, "gripper": 30.0},
        "end_state": {"shoulder_pan": 100.0, "shoulder_lift": 114.6, "elbow_flex": 69.3, "wrist_flex": 70.0, "wrist_roll": 60.0, "gripper": 30.0},
        "leader_start_state": {"shoulder_pan": 100.0, "shoulder_lift": 90.0, "elbow_flex": 80.0, "wrist_flex": 70.0, "wrist_roll": 60.0, "gripper": 30.0},
        "leader_end_state": {"shoulder_pan": 100.0, "shoulder_lift": 114.6, "elbow_flex": 69.3, "wrist_flex": 70.0, "wrist_roll": 60.0, "gripper": 30.0},
        "follower_start_state": {"shoulder_pan": 100.0, "shoulder_lift": 90.0, "elbow_flex": 80.0, "wrist_flex": 70.0, "wrist_roll": 60.0, "gripper": 30.0},
        "follower_end_state": {"shoulder_pan": 100.0, "shoulder_lift": 114.6, "elbow_flex": 69.3, "wrist_flex": 70.0, "wrist_roll": 60.0, "gripper": 30.0},
        "deltas": [
            {"motor": "elbow_flex", "delta": -10.7},
            {"motor": "gripper", "delta": -0.4},
            {"motor": "shoulder_lift", "delta": 24.6},
            {"motor": "wrist_flex", "delta": -10.9},
            {"motor": "wrist_roll", "delta": -0.17},
        ],
        "human_note": "mixed reach primitive",
        "recorded_at": "2026-06-23T00:00:00",
        "sample_count": 2,
    }
    filter_path = tmp_path / "reach_filter_leader_recorded_primitives.json"
    filter_path.write_text(json.dumps(filter_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    filter_grounding = {
        "phase": "grounded_dry_run",
        "instruction": "penを取って",
        "requested_target_name": "pen",
        "raw_target_name": "pen",
        "normalized_target_name": "pen",
        "target_name_match": True,
        "instruction_target_match": True,
        "instruction_target_expected": "pen",
        "target_visible": True,
        "confidence": 0.82,
        "target_location": "left front",
        "target_grid": {"x": -1.0, "y": 1.0, "x_label": "left", "y_label": "front"},
        "max_steps": 5,
        "confidence_threshold": 0.6,
        "steps_evaluated": 1,
        "final_selected_primitive": "move_forward_small",
        "primitive_sequence": ["move_forward_small"],
        "target_reached_candidate": False,
        "completed": True,
        "dry_run": True,
        "executed": False,
    }
    filter_grounding_path = tmp_path / "grounding_filter" / "summary.json"
    filter_grounding_path.parent.mkdir(parents=True, exist_ok=True)
    filter_grounding_path.write_text(json.dumps(filter_grounding, ensure_ascii=False, indent=2), encoding="utf-8")
    filter_grounding_md = tmp_path / "grounding_filter" / "summary.md"
    filter_grounding_md.write_text("# grounding\n", encoding="utf-8")

    def fake_grounding_filter(*, instruction, target_name, max_steps, confidence_threshold, grounding_log_dir=None, **kwargs):
        del instruction, target_name, max_steps, confidence_threshold, grounding_log_dir, kwargs
        return filter_grounding, filter_grounding_path, filter_grounding_md

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "run_so101_vlm_grounded_dry_run", fake_grounding_filter)

    captured_filter_robot = {}

    class FakeExecutorFilter:
        def __init__(self, *args, **kwargs):
            del args, kwargs
            self.robot = FakeFollower()

        def ensure_connected(self):
            self.robot.connect()
            captured_filter_robot["robot"] = self.robot
            return self.robot

        def disconnect(self):
            self.robot.disconnect()

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "LeRobotSOARMExecutor", FakeExecutorFilter)
    summary_filter, _, _ = run_so101_vlm_primitive_reach_module.run_so101_vlm_primitive_reach(
        instruction="penを取って",
        target_name="pen",
        max_steps=5,
        confidence_threshold=0.6,
        primitive_source="leader_recorded",
        leader_primitive_path=filter_path,
        dry_run=False,
        i_understand_this_will_move_robot=True,
        log_dir=tmp_path / "primitive_reach_filter",
    )
    metadata_filter = json.loads((Path(summary_filter["run_dir"]) / "metadata.json").read_text(encoding="utf-8"))
    filtered_robot = captured_filter_robot["robot"]
    assert metadata_filter["steps"][0]["execution"]["status"] == "ok"
    assert metadata_filter["steps"][0]["execution_mode"] == "relative_delta"
    assert metadata_filter["steps"][0]["motor_filter"]["enabled"] is True
    assert metadata_filter["steps"][0]["motor_filter"]["filter_name"] == "reach_allowed_motors_v1"
    assert metadata_filter["steps"][0]["motor_filter"]["deltas_before_filter"] == [
        {"motor": "elbow_flex", "delta": -10.7},
        {"motor": "gripper", "delta": -0.4},
        {"motor": "shoulder_lift", "delta": 24.6},
        {"motor": "wrist_flex", "delta": -10.9},
        {"motor": "wrist_roll", "delta": -0.17},
    ]
    assert metadata_filter["steps"][0]["motor_filter"]["deltas_after_filter"] == [
        {"motor": "elbow_flex", "delta": -10.7},
        {"motor": "shoulder_lift", "delta": 24.6},
    ]
    assert filtered_robot.sent_actions[0]["shoulder_pan.pos"] == 100.0
    assert filtered_robot.sent_actions[0]["shoulder_lift.pos"] == 114.6
    assert filtered_robot.sent_actions[0]["elbow_flex.pos"] == 69.3
    assert filtered_robot.sent_actions[0]["wrist_flex.pos"] == 70.0
    assert filtered_robot.sent_actions[0]["wrist_roll.pos"] == 60.0
    assert filtered_robot.sent_actions[0]["gripper.pos"] == 30.0

    empty_filter_payload = json.loads(output_path.read_text(encoding="utf-8"))
    empty_filter_payload["primitives"]["move_back_small"] = {
        "enabled": True,
        "source": "leader_recorded",
        "execution_mode": "relative_delta",
        "record_mode": "start_end_delta",
        "record_seconds": 0.2,
        "sample_hz": 5.0,
        "repeat": 1,
        "settle_s": 0.0,
        "start_state": {"shoulder_pan": 100.0, "shoulder_lift": 90.0, "elbow_flex": 80.0, "wrist_flex": 70.0, "wrist_roll": 60.0, "gripper": 30.0},
        "end_state": {"shoulder_pan": 100.0, "shoulder_lift": 90.0, "elbow_flex": 80.0, "wrist_flex": 69.1, "wrist_roll": 59.8, "gripper": 29.6},
        "leader_start_state": {"shoulder_pan": 100.0, "shoulder_lift": 90.0, "elbow_flex": 80.0, "wrist_flex": 70.0, "wrist_roll": 60.0, "gripper": 30.0},
        "leader_end_state": {"shoulder_pan": 100.0, "shoulder_lift": 90.0, "elbow_flex": 80.0, "wrist_flex": 69.1, "wrist_roll": 59.8, "gripper": 29.6},
        "follower_start_state": {"shoulder_pan": 100.0, "shoulder_lift": 90.0, "elbow_flex": 80.0, "wrist_flex": 70.0, "wrist_roll": 60.0, "gripper": 30.0},
        "follower_end_state": {"shoulder_pan": 100.0, "shoulder_lift": 90.0, "elbow_flex": 80.0, "wrist_flex": 69.1, "wrist_roll": 59.8, "gripper": 29.6},
        "deltas": [
            {"motor": "gripper", "delta": -0.4},
            {"motor": "wrist_flex", "delta": -0.9},
            {"motor": "wrist_roll", "delta": -0.2},
        ],
        "human_note": "excluded reach primitive",
        "recorded_at": "2026-06-23T00:00:00",
        "sample_count": 2,
    }
    empty_filter_path = tmp_path / "reach_filter_empty_leader_recorded_primitives.json"
    empty_filter_path.write_text(json.dumps(empty_filter_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    empty_grounding = {
        "phase": "grounded_dry_run",
        "instruction": "penを取って",
        "requested_target_name": "pen",
        "raw_target_name": "pen",
        "normalized_target_name": "pen",
        "target_name_match": True,
        "instruction_target_match": True,
        "instruction_target_expected": "pen",
        "target_visible": True,
        "confidence": 0.82,
        "target_location": "left front",
        "target_grid": {"x": -1.0, "y": 1.0, "x_label": "left", "y_label": "front"},
        "max_steps": 5,
        "confidence_threshold": 0.6,
        "steps_evaluated": 1,
        "final_selected_primitive": "move_back_small",
        "primitive_sequence": ["move_back_small"],
        "target_reached_candidate": False,
        "completed": True,
        "dry_run": True,
        "executed": False,
    }
    empty_grounding_path = tmp_path / "grounding_empty" / "summary.json"
    empty_grounding_path.parent.mkdir(parents=True, exist_ok=True)
    empty_grounding_path.write_text(json.dumps(empty_grounding, ensure_ascii=False, indent=2), encoding="utf-8")
    empty_grounding_md = tmp_path / "grounding_empty" / "summary.md"
    empty_grounding_md.write_text("# grounding\n", encoding="utf-8")

    def fake_grounding_empty(*, instruction, target_name, max_steps, confidence_threshold, grounding_log_dir=None, **kwargs):
        del instruction, target_name, max_steps, confidence_threshold, grounding_log_dir, kwargs
        return empty_grounding, empty_grounding_path, empty_grounding_md

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "run_so101_vlm_grounded_dry_run", fake_grounding_empty)
    summary_empty, _, _ = run_so101_vlm_primitive_reach_module.run_so101_vlm_primitive_reach(
        instruction="penを取って",
        target_name="pen",
        max_steps=5,
        confidence_threshold=0.6,
        primitive_source="leader_recorded",
        leader_primitive_path=empty_filter_path,
        dry_run=False,
        i_understand_this_will_move_robot=True,
        log_dir=tmp_path / "primitive_reach_filter_empty",
    )
    metadata_empty = json.loads((Path(summary_empty["run_dir"]) / "metadata.json").read_text(encoding="utf-8"))
    assert metadata_empty["steps"][0]["execution"]["status"] == "no_allowed_motors_after_filter"
    assert metadata_empty["steps"][0]["execution"]["executed"] is False
    assert metadata_empty["steps"][0]["motor_filter"]["deltas_after_filter"] == []

    trajectory_path = tmp_path / "trajectory_unsupported.json"
    trajectory_payload = json.loads(output_path.read_text(encoding="utf-8"))
    trajectory_payload["primitives"]["move_left_small"]["trajectory"] = [{"t": 0.0, "state": {"shoulder_pan": 100.0}}]
    trajectory_path.write_text(json.dumps(trajectory_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="trajectory mode is unsupported"):
        so101_vlm_primitive_motion_module.load_primitive_motor_presets(trajectory_path)

    grounding_summary = {
        "phase": "grounded_dry_run",
        "instruction": "penを取って",
        "requested_target_name": "pen",
        "raw_target_name": "pen",
        "normalized_target_name": "pen",
        "target_name_match": True,
        "instruction_target_match": True,
        "instruction_target_expected": "pen",
        "target_visible": True,
        "confidence": 0.82,
        "target_location": "left front",
        "target_grid": {"x": -1.0, "y": 1.0, "x_label": "left", "y_label": "front"},
        "max_steps": 5,
        "confidence_threshold": 0.6,
        "steps_evaluated": 1,
        "final_selected_primitive": "move_left_small",
        "primitive_sequence": ["move_left_small"],
        "target_reached_candidate": False,
        "completed": True,
        "dry_run": True,
        "executed": False,
    }
    grounding_summary_path = tmp_path / "grounding" / "summary.json"
    grounding_summary_path.parent.mkdir(parents=True, exist_ok=True)
    grounding_summary_path.write_text(json.dumps(grounding_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    grounding_markdown_path = tmp_path / "grounding" / "summary.md"
    grounding_markdown_path.write_text("# grounding\n", encoding="utf-8")

    grounding_calls = {"count": 0}

    def fake_grounding(*, instruction, target_name, max_steps, confidence_threshold, grounding_log_dir=None, **kwargs):
        del instruction, target_name, max_steps, confidence_threshold, grounding_log_dir, kwargs
        grounding_calls["count"] += 1
        return grounding_summary, grounding_summary_path, grounding_markdown_path

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "run_so101_vlm_grounded_dry_run", fake_grounding)

    summary_dry, _, _ = run_so101_vlm_primitive_reach_module.run_so101_vlm_primitive_reach(
        instruction="penを取って",
        target_name="pen",
        max_steps=5,
        confidence_threshold=0.6,
        primitive_source="leader_recorded",
        leader_primitive_path=output_path,
        dry_run=True,
        i_understand_this_will_move_robot=False,
        log_dir=tmp_path / "primitive_reach_dry",
    )
    assert grounding_calls["count"] == 1
    metadata_dry = json.loads((Path(summary_dry["run_dir"]) / "metadata.json").read_text(encoding="utf-8"))
    assert metadata_dry["primitive_source"] == "leader_recorded"
    assert metadata_dry["leader_primitive_path"] == str(output_path)
    assert metadata_dry["execution_mode"] == "relative_delta"
    assert metadata_dry["steps"][0]["primitive_loaded"] is True
    assert metadata_dry["steps"][0]["execution_mode"] == "relative_delta"
    assert metadata_dry["steps"][0]["execution"]["status"] == "dry_run_not_executed"
    assert metadata_dry["steps"][0]["execution"]["source"] == "leader_recorded"

    class FakeExecutorReplay:
        def __init__(self, *args, **kwargs):
            del args, kwargs
            self.robot = FakeFollower()

        def ensure_connected(self):
            self.robot.connect()
            return self.robot

        def disconnect(self):
            self.robot.disconnect()

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "LeRobotSOARMExecutor", FakeExecutorReplay)
    monkeypatch.setattr(so101_vlm_primitive_motion_module.time, "sleep", lambda *_args, **_kwargs: None)
    summary_live, _, _ = run_so101_vlm_primitive_reach_module.run_so101_vlm_primitive_reach(
        instruction="penを取って",
        target_name="pen",
        max_steps=5,
        confidence_threshold=0.6,
        primitive_source="leader_recorded",
        leader_primitive_path=output_path,
        dry_run=False,
        i_understand_this_will_move_robot=True,
        log_dir=tmp_path / "primitive_reach_live",
    )
    metadata_live = json.loads((Path(summary_live["run_dir"]) / "metadata.json").read_text(encoding="utf-8"))
    assert summary_live["steps_executed"] == 1
    assert metadata_live["steps"][0]["primitive_enabled"] is True
    assert metadata_live["steps"][0]["execution_mode"] == "relative_delta"
    assert metadata_live["steps"][0]["execution"]["executed"] is True
    assert metadata_live["steps"][0]["execution"]["status"] == "ok"
    assert metadata_live["steps"][0]["execution"]["source"] == "leader_recorded"
    assert metadata_live["steps"][0]["motion_observation"]["state_delta_l2"] is not None

    def fail_if_called(*args, **kwargs):
        del args, kwargs
        raise AssertionError("VLM grounding should not be called in calibration mode")

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "run_so101_vlm_grounded_dry_run", fail_if_called)
    summary_calibration, _, _ = run_so101_vlm_primitive_reach_module.run_so101_vlm_primitive_reach(
        instruction="penを取って",
        target_name="pen",
        max_steps=5,
        confidence_threshold=0.6,
        primitive_source="leader_recorded",
        leader_primitive_path=calibration_path,
        calibration_mode=True,
        force_primitive="reach_start_pose",
        dry_run=True,
        i_understand_this_will_move_robot=False,
        log_dir=tmp_path / "primitive_reach_calibration",
    )
    metadata_calibration = json.loads((Path(summary_calibration["run_dir"]) / "metadata.json").read_text(encoding="utf-8"))
    assert summary_calibration["calibration_mode"] is True
    assert metadata_calibration["steps"][0]["forced_primitive"] == "reach_start_pose"
    assert metadata_calibration["primitive_source"] == "leader_recorded"
    assert metadata_calibration["execution_mode"] == "absolute_pose"
    assert metadata_calibration["steps"][0]["execution"]["status"] == "dry_run_not_executed"

    with pytest.raises(ValueError, match="non-empty `deltas` list"):
        run_so101_vlm_primitive_reach_module.run_so101_vlm_primitive_reach(
            instruction="penを取って",
            target_name="pen",
            max_steps=5,
            confidence_threshold=0.6,
            primitive_source="leader_recorded",
            leader_primitive_path=calibration_path,
            calibration_mode=True,
            force_primitive="move_forward_small",
            dry_run=True,
            i_understand_this_will_move_robot=False,
            log_dir=tmp_path / "primitive_reach_calibration_invalid_move",
        )

    with pytest.raises(ValueError, match="required when --calibration-mode=true"):
        run_so101_vlm_primitive_reach_module.run_so101_vlm_primitive_reach(
            instruction="penを取って",
            target_name="pen",
            max_steps=5,
            confidence_threshold=0.6,
            primitive_source="leader_recorded",
            leader_primitive_path=output_path,
            calibration_mode=True,
            force_primitive=None,
            dry_run=True,
            i_understand_this_will_move_robot=False,
            log_dir=tmp_path / "primitive_reach_calibration_error",
        )

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "run_so101_vlm_grounded_dry_run", fake_grounding)
    disabled_path = tmp_path / "disabled.json"
    disabled_payload = json.loads(output_path.read_text(encoding="utf-8"))
    disabled_payload["primitives"]["move_left_small"]["enabled"] = False
    disabled_path.write_text(json.dumps(disabled_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    summary_disabled, _, _ = run_so101_vlm_primitive_reach_module.run_so101_vlm_primitive_reach(
        instruction="penを取って",
        target_name="pen",
        max_steps=5,
        confidence_threshold=0.6,
        primitive_source="leader_recorded",
        leader_primitive_path=disabled_path,
        dry_run=False,
        i_understand_this_will_move_robot=True,
        log_dir=tmp_path / "primitive_reach_disabled",
    )
    metadata_disabled = json.loads((Path(summary_disabled["run_dir"]) / "metadata.json").read_text(encoding="utf-8"))
    assert metadata_disabled["steps"][0]["execution"]["status"] == "preset_disabled"

    missing_path = tmp_path / "missing.json"
    missing_payload = json.loads(output_path.read_text(encoding="utf-8"))
    del missing_payload["primitives"]["move_left_small"]
    missing_path.write_text(json.dumps(missing_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    summary_missing, _, _ = run_so101_vlm_primitive_reach_module.run_so101_vlm_primitive_reach(
        instruction="penを取って",
        target_name="pen",
        max_steps=5,
        confidence_threshold=0.6,
        primitive_source="leader_recorded",
        leader_primitive_path=missing_path,
        dry_run=False,
        i_understand_this_will_move_robot=True,
        log_dir=tmp_path / "primitive_reach_missing",
    )
    metadata_missing = json.loads((Path(summary_missing["run_dir"]) / "metadata.json").read_text(encoding="utf-8"))
    assert metadata_missing["steps"][0]["execution"]["status"] == "preset_missing"


def test_phase24c_leader_recorded_primitive_absolute_pose_record_and_replay(tmp_path, monkeypatch):
    assert Path("scripts/record_so101_leader_primitive.py").exists()
    assert "absolute_pose" in Path("results/so101_lab/vlm/README.md").read_text(encoding="utf-8")

    class FakeLeaderPose:
        def __init__(self, config):
            self.config = config
            self.is_connected = False
            self._states = [
                {
                    "shoulder_pan.pos": 100.0,
                    "shoulder_lift.pos": 90.0,
                    "elbow_flex.pos": 80.0,
                    "wrist_flex.pos": 70.0,
                    "wrist_roll.pos": 60.0,
                    "gripper.pos": 30.0,
                },
                {
                    "shoulder_pan.pos": 111.0,
                    "shoulder_lift.pos": 99.0,
                    "elbow_flex.pos": 50.0,
                    "wrist_flex.pos": 77.0,
                    "wrist_roll.pos": 66.0,
                    "gripper.pos": 35.0,
                },
            ]
            self._index = 0

        def connect(self, calibrate=False):
            del calibrate
            self.is_connected = True

        def disconnect(self):
            self.is_connected = False

        def get_action(self):
            state = self._states[min(self._index, len(self._states) - 1)]
            self._index += 1
            return dict(state)

    class FakeFollowerPose:
        def __init__(self):
            self.is_connected = False
            self._states = [
                {
                    "shoulder_pan.pos": 10.0,
                    "shoulder_lift.pos": 20.0,
                    "elbow_flex.pos": 30.0,
                    "wrist_flex.pos": 40.0,
                    "wrist_roll.pos": 50.0,
                    "gripper.pos": 60.0,
                },
                {
                    "shoulder_pan.pos": 10.0,
                    "shoulder_lift.pos": 20.0,
                    "elbow_flex.pos": 93.0,
                    "wrist_flex.pos": 40.0,
                    "wrist_roll.pos": 50.0,
                    "gripper.pos": 60.0,
                },
            ]
            self.state = {
                "shoulder_pan.pos": 10.0,
                "shoulder_lift.pos": 20.0,
                "elbow_flex.pos": 30.0,
                "wrist_flex.pos": 40.0,
                "wrist_roll.pos": 50.0,
                "gripper.pos": 60.0,
            }
            self.sent_actions = []
            self._index = 0

        def connect(self, calibrate=False):
            del calibrate
            self.is_connected = True

        def disconnect(self):
            self.is_connected = False

        def get_observation(self):
            state = self._states[min(self._index, len(self._states) - 1)]
            self._index += 1
            self.state = dict(state)
            return dict(self.state)

        def send_action(self, action):
            self.sent_actions.append(dict(action))
            self.state.update(action)
            return dict(self.state)

    class FakeExecutorPose:
        def __init__(self, *args, **kwargs):
            del args, kwargs
            self.robot = FakeFollowerPose()

        def ensure_connected(self):
            self.robot.connect()
            return self.robot

        def disconnect(self):
            self.robot.disconnect()

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "make_teleoperator_from_config", lambda config: FakeLeaderPose(config))
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "LeRobotSOARMExecutor", FakeExecutorPose)
    monkeypatch.setattr(so101_vlm_primitive_motion_module.time, "sleep", lambda *_args, **_kwargs: None)

    pose_output_path = tmp_path / "leader_recorded_pose_primitives.json"
    record_summary, _, _ = so101_vlm_primitive_motion_module.record_leader_recorded_primitive(
        primitive_name="reach_start_pose",
        execution_mode="absolute_pose",
        leader_port="/dev/cu.leader",
        follower_port="/dev/cu.follower",
        record_seconds=0.2,
        output_path=pose_output_path,
        sample_hz=5.0,
        settle_s=0.0,
        human_note="Recorded absolute pose.",
    )
    assert record_summary["execution_mode"] == "absolute_pose"
    pose_payload = json.loads(pose_output_path.read_text(encoding="utf-8"))
    pose_entry = pose_payload["primitives"]["reach_start_pose"]
    assert pose_entry["execution_mode"] == "absolute_pose"
    assert pose_entry["record_mode"] == "start_end_pose"
    assert pose_entry["absolute_pose_source"] == "leader"
    assert pose_entry["target_state"] == {
        "shoulder_pan": 111.0,
        "shoulder_lift": 99.0,
        "elbow_flex": 50.0,
        "wrist_flex": 77.0,
        "wrist_roll": 66.0,
        "gripper": 35.0,
    }

    loaded_pose = so101_vlm_primitive_motion_module.load_primitive_motor_presets(pose_output_path)
    assert loaded_pose["presets"]["reach_start_pose"]["execution_mode"] == "absolute_pose"
    assert loaded_pose["presets"]["reach_start_pose"]["target_state"]["shoulder_pan"] == 111.0
    assert loaded_pose["presets"]["reach_start_pose"]["target_state"]["elbow_flex"] == 50.0

    empty_deltas_path = tmp_path / "leader_recorded_pose_empty_deltas.json"
    empty_deltas_payload = json.loads(pose_output_path.read_text(encoding="utf-8"))
    empty_deltas_payload["primitives"]["reach_start_pose"]["deltas"] = []
    empty_deltas_path.write_text(json.dumps(empty_deltas_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    empty_deltas_loaded = so101_vlm_primitive_motion_module.load_primitive_motor_presets(empty_deltas_path)
    assert empty_deltas_loaded["presets"]["reach_start_pose"]["execution_mode"] == "absolute_pose"
    assert empty_deltas_loaded["presets"]["reach_start_pose"]["deltas"] == []

    missing_target_state_path = tmp_path / "leader_recorded_pose_missing_target.json"
    missing_target_payload = json.loads(pose_output_path.read_text(encoding="utf-8"))
    del missing_target_payload["primitives"]["reach_start_pose"]["target_state"]
    missing_target_payload["primitives"]["reach_start_pose"]["deltas"] = []
    missing_target_state_path.write_text(json.dumps(missing_target_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty `target_state` object"):
        so101_vlm_primitive_motion_module.load_primitive_motor_presets(missing_target_state_path)

    relative_empty_deltas_path = tmp_path / "leader_recorded_relative_empty_deltas.json"
    relative_empty_payload = json.loads(pose_output_path.read_text(encoding="utf-8"))
    relative_empty_payload["primitives"]["move_left_small"] = {
        "enabled": True,
        "source": "leader_recorded",
        "execution_mode": "relative_delta",
        "record_mode": "start_end_delta",
        "record_seconds": 0.2,
        "sample_hz": 5.0,
        "repeat": 1,
        "settle_s": 0.0,
        "start_state": {"shoulder_pan": 100.0},
        "end_state": {"shoulder_pan": 90.0},
        "leader_start_state": {"shoulder_pan": 100.0},
        "leader_end_state": {"shoulder_pan": 90.0},
        "follower_start_state": {"shoulder_pan": 100.0},
        "follower_end_state": {"shoulder_pan": 90.0},
        "deltas": [],
        "human_note": "relative empty delta",
        "recorded_at": "2026-06-23T00:00:00",
        "sample_count": 2,
    }
    relative_empty_deltas_path.write_text(json.dumps(relative_empty_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty `deltas` list"):
        so101_vlm_primitive_motion_module.load_primitive_motor_presets(relative_empty_deltas_path)

    def fail_if_called(*args, **kwargs):
        del args, kwargs
        raise AssertionError("VLM grounding should not be called in pose calibration mode")

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "run_so101_vlm_grounded_dry_run", fail_if_called)
    absolute_pose_clock = {"value": 0.0}

    def fake_absolute_pose_perf_counter():
        absolute_pose_clock["value"] += 0.07
        return absolute_pose_clock["value"]

    monkeypatch.setattr(so101_vlm_primitive_motion_module.time, "perf_counter", fake_absolute_pose_perf_counter)
    monkeypatch.setattr(so101_vlm_primitive_motion_module.time, "sleep", lambda *_args, **_kwargs: None)
    summary_pose, _, _ = run_so101_vlm_primitive_reach_module.run_so101_vlm_primitive_reach(
        instruction="calibration",
        target_name="pen",
        max_steps=5,
        confidence_threshold=0.6,
        primitive_source="leader_recorded",
        leader_primitive_path=pose_output_path,
        calibration_mode=True,
        force_primitive="reach_start_pose",
        dry_run=False,
        i_understand_this_will_move_robot=True,
        log_dir=tmp_path / "primitive_reach_pose",
        absolute_pose_duration_s=0.18,
        absolute_pose_control_hz=20.0,
    )
    assert summary_pose["execution_mode"] == "absolute_pose"
    assert summary_pose["action_to_send"]["shoulder_pan.pos"] == 111.0
    assert summary_pose["current_state_before"]["state_keys"]
    assert summary_pose["current_state_after"]["state_keys"]
    assert summary_pose["abs_error_before"]
    assert summary_pose["abs_error_after"]
    assert summary_pose["abs_error_after_move"]
    assert summary_pose["abs_error_after_hold"]
    assert summary_pose["motor_filter_applied"] is False
    assert summary_pose["absolute_pose_duration_s"] == 0.18
    assert summary_pose["absolute_pose_hold_s"] == 1.0
    assert summary_pose["absolute_pose_control_hz"] == 20.0
    assert summary_pose["send_action_count"] > 1
    assert summary_pose["move_send_action_count"] > 0
    assert summary_pose["hold_send_action_count"] > 0
    assert summary_pose["first_action_sent_at"] is not None
    assert summary_pose["last_action_sent_at"] is not None
    assert summary_pose["observed_state_samples"] > 0
    assert summary_pose["max_abs_error_joint_before"]["joint"]
    assert summary_pose["max_abs_error_joint_after"]["joint"]

    assert so101_vlm_primitive_motion_module._primitive_execution_mode("reach_start_pose") == "absolute_pose"
    assert so101_vlm_primitive_motion_module._filter_reach_primitive_deltas(
        "reach_start_pose",
        [{"motor": "shoulder_pan", "delta": -10.0}, {"motor": "gripper", "delta": -1.0}],
    )["enabled"] is False


def test_phase24d_record_so101_leader_primitive_cli_execution_mode(tmp_path, monkeypatch):
    captured: dict[str, Any] = {}

    def fake_record_leader_recorded_primitive(**kwargs):
        captured.update(kwargs)
        summary = {"primitive_name": kwargs["primitive_name"], "execution_mode": kwargs["execution_mode"]}
        summary_path = tmp_path / "summary.json"
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        markdown_path = tmp_path / "summary.md"
        markdown_path.write_text("# summary\n", encoding="utf-8")
        return summary, summary_path, markdown_path

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "record_leader_recorded_primitive", fake_record_leader_recorded_primitive)
    code = so101_vlm_primitive_motion_module.record_so101_leader_primitive_cli(
        [
            "--primitive-name",
            "reach_start_pose",
            "--execution-mode",
            "absolute_pose",
            "--absolute-pose-source",
            "follower",
            "--leader-port",
            "/dev/cu.leader",
            "--follower-port",
            "/dev/cu.follower",
        ]
    )
    assert code == 0
    assert captured["primitive_name"] == "reach_start_pose"
    assert captured["execution_mode"] == "absolute_pose"
    assert captured["absolute_pose_source"] == "follower"


def test_phase24d_run_so101_vlm_primitive_reach_cli_absolute_pose_args(tmp_path, monkeypatch):
    captured: dict[str, Any] = {}

    def fake_run_so101_vlm_primitive_reach(**kwargs):
        captured.update(kwargs)
        summary = {"run_dir": str(tmp_path / "run"), "absolute_pose_duration_s": kwargs["absolute_pose_duration_s"]}
        summary_path = tmp_path / "summary.json"
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        markdown_path = tmp_path / "summary.md"
        markdown_path.write_text("# summary\n", encoding="utf-8")
        return summary, summary_path, markdown_path

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "run_so101_vlm_primitive_reach", fake_run_so101_vlm_primitive_reach)
    monkeypatch.setattr(run_so101_vlm_primitive_reach_module, "run_so101_vlm_primitive_reach", fake_run_so101_vlm_primitive_reach)
    code = run_so101_vlm_primitive_reach_module.run_so101_vlm_primitive_reach_cli(
        [
            "--instruction",
            "calibration",
            "--target-name",
            "pen",
            "--absolute-pose-duration-s",
            "0.18",
            "--absolute-pose-hold-s",
            "0.12",
            "--absolute-pose-control-hz",
            "20.0",
            "--absolute-pose-tolerance",
            "0.05",
        ]
    )
    assert code == 0
    assert captured["absolute_pose_duration_s"] == 0.18
    assert captured["absolute_pose_hold_s"] == 0.12
    assert captured["absolute_pose_control_hz"] == 20.0
    assert captured["absolute_pose_tolerance"] == 0.05
    assert captured["absolute_pose_send_mode"] == "interpolate"


def test_phase24e_record_so101_follower_pose(tmp_path, monkeypatch, capsys):
    assert Path("scripts/record_so101_follower_pose.py").exists()
    assert "record_so101_follower_pose.py" in Path("results/so101_lab/vlm/README.md").read_text(encoding="utf-8")

    class FakeFollowerPoseOnly:
        def __init__(self, *args, **kwargs):
            del args, kwargs
            self.is_connected = False
            self.sent_actions = []
            self.state = {
                "shoulder_pan.pos": 10.0,
                "shoulder_lift.pos": 20.0,
                "elbow_flex.pos": 93.0,
                "wrist_flex.pos": 40.0,
                "wrist_roll.pos": 50.0,
                "gripper.pos": 60.0,
            }

        def ensure_connected(self):
            self.is_connected = True
            return self

        def connect(self, calibrate=False):
            del calibrate
            self.is_connected = True

        def disconnect(self):
            self.is_connected = False

        def get_observation(self):
            return dict(self.state)

        def send_action(self, action):
            self.sent_actions.append(dict(action))
            self.state.update(action)
            return dict(self.state)

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "LeRobotSOARMExecutor", FakeFollowerPoseOnly)
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "make_teleoperator_from_config", lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("leader must not be used")))

    output_path = tmp_path / "follower_pose_primitives.json"
    summary, summary_path, markdown_path = so101_vlm_primitive_motion_module.record_follower_current_pose(
        primitive_name="reach_start_pose",
        follower_port="/dev/cu.follower",
        output_path=output_path,
        print_only=False,
    )
    assert summary["execution_mode"] == "absolute_pose"
    assert summary["record_mode"] == "follower_current_pose"
    assert summary["absolute_pose_source"] == "follower"
    assert summary["target_state"]["elbow_flex"] == 93.0
    assert summary_path is not None and summary_path.exists()
    assert markdown_path is not None and markdown_path.exists()
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["primitives"]["reach_start_pose"]["target_state"]["elbow_flex"] == 93.0
    assert payload["primitives"]["reach_start_pose"]["deltas"] == []

    loaded = so101_vlm_primitive_motion_module.load_primitive_motor_presets(output_path)
    assert loaded["presets"]["reach_start_pose"]["execution_mode"] == "absolute_pose"
    assert loaded["presets"]["reach_start_pose"]["deltas"] == []

    absolute_pose_clock = {"value": 0.0}

    def fake_absolute_pose_perf_counter():
        absolute_pose_clock["value"] += 0.07
        return absolute_pose_clock["value"]

    monkeypatch.setattr(so101_vlm_primitive_motion_module.time, "perf_counter", fake_absolute_pose_perf_counter)
    monkeypatch.setattr(so101_vlm_primitive_motion_module.time, "sleep", lambda *_args, **_kwargs: None)
    replay_robot = FakeFollowerPoseOnly()
    replay_robot.state = {
        "shoulder_pan.pos": 1.0,
        "shoulder_lift.pos": 2.0,
        "elbow_flex.pos": 3.0,
        "wrist_flex.pos": 4.0,
        "wrist_roll.pos": 5.0,
        "gripper.pos": 6.0,
    }
    replay_result = so101_vlm_primitive_motion_module.execute_primitive_preset_motion(
        replay_robot,
        "reach_start_pose",
        loaded["presets"]["reach_start_pose"],
        absolute_pose_duration_s=0.18,
        absolute_pose_hold_s=0.12,
        absolute_pose_control_hz=20.0,
        absolute_pose_tolerance=0.1,
    )
    assert replay_result["execution_mode"] == "absolute_pose"
    assert replay_result["action_to_send"]["elbow_flex.pos"] == 93.0
    assert replay_robot.sent_actions[0]["elbow_flex.pos"] == 93.0
    assert replay_result["command_sequence"][0]["elbow_flex.pos"] == 93.0
    assert replay_result["command_sequence"][-1]["elbow_flex.pos"] == 93.0
    assert replay_result["target_state"]["elbow_flex.pos"] == 93.0
    assert replay_result["move_send_action_count"] == 1
    assert replay_result["hold_send_action_count"] > 0
    assert replay_result["send_action_count"] == replay_result["move_send_action_count"] + replay_result["hold_send_action_count"]
    assert replay_result["abs_error_after_move"]["elbow_flex.pos"] == 0.0
    assert replay_result["abs_error_after"]["elbow_flex.pos"] == 0.0
    assert replay_result["first_action_sent_at"] is not None
    assert replay_result["last_action_sent_at"] is not None
    assert replay_result["observed_state_samples"] > 0

    class FakeAbsolutePoseReplayRobot:
        def __init__(self):
            self.is_connected = False
            self.state = {
                "shoulder_pan.pos": 1.0,
                "shoulder_lift.pos": 2.0,
                "elbow_flex.pos": 3.0,
                "wrist_flex.pos": 4.0,
                "wrist_roll.pos": 5.0,
                "gripper.pos": 6.0,
            }
            self.sent_actions = []

        def get_observation(self):
            return dict(self.state)

        def send_action(self, action):
            self.sent_actions.append(dict(action))
            self.state.update(action)
            return dict(self.state)
    absolute_pose_robot = FakeAbsolutePoseReplayRobot()
    absolute_pose_result = so101_vlm_primitive_motion_module.execute_primitive_preset_motion(
        absolute_pose_robot,
        "reach_start_pose",
        loaded["presets"]["reach_start_pose"],
        absolute_pose_duration_s=0.18,
        absolute_pose_hold_s=0.12,
        absolute_pose_control_hz=20.0,
        absolute_pose_tolerance=0.1,
    )
    assert absolute_pose_result["execution_mode"] == "absolute_pose"
    assert absolute_pose_result["send_action_count"] > 1
    assert absolute_pose_result["move_send_action_count"] > 0
    assert absolute_pose_result["hold_send_action_count"] > 0
    assert absolute_pose_result["action_to_send"] == absolute_pose_result["target_state"]
    assert absolute_pose_robot.sent_actions[0]["shoulder_pan.pos"] == 10.0
    assert absolute_pose_robot.sent_actions[0]["shoulder_lift.pos"] == 20.0
    assert absolute_pose_robot.sent_actions[0]["elbow_flex.pos"] == 93.0
    assert absolute_pose_robot.sent_actions[0]["wrist_flex.pos"] == 40.0
    assert absolute_pose_robot.sent_actions[0]["wrist_roll.pos"] == 50.0
    assert absolute_pose_robot.sent_actions[0]["gripper.pos"] == 60.0
    assert absolute_pose_result["motor_filter_applied"] is False
    assert absolute_pose_result["abs_error_before"]["elbow_flex.pos"] > absolute_pose_result["abs_error_after"]["elbow_flex.pos"]
    assert absolute_pose_result["abs_error_after"]["elbow_flex.pos"] == 0.0
    assert absolute_pose_result["abs_error_after_move"]["elbow_flex.pos"] == 0.0
    assert absolute_pose_result["absolute_pose_duration_s"] == 0.18
    assert absolute_pose_result["absolute_pose_hold_s"] == 0.12
    assert absolute_pose_result["absolute_pose_control_hz"] == 20.0
    assert absolute_pose_result["absolute_pose_send_mode"] == "interpolate"
    assert absolute_pose_result["absolute_pose_direct_sent"] is False
    assert absolute_pose_result["absolute_pose_duration_ignored"] is False

    direct_pose_robot = FakeAbsolutePoseReplayRobot()
    direct_pose_result = so101_vlm_primitive_motion_module.execute_primitive_preset_motion(
        direct_pose_robot,
        "reach_start_pose",
        loaded["presets"]["reach_start_pose"],
        absolute_pose_duration_s=0.18,
        absolute_pose_hold_s=0.12,
        absolute_pose_control_hz=20.0,
        absolute_pose_tolerance=0.1,
        absolute_pose_send_mode="direct",
    )
    assert direct_pose_result["execution_mode"] == "absolute_pose"
    assert direct_pose_result["absolute_pose_send_mode"] == "direct"
    assert direct_pose_result["absolute_pose_direct_sent"] is True
    assert direct_pose_result["absolute_pose_duration_ignored"] is True
    assert direct_pose_result["move_send_action_count"] == 1
    assert direct_pose_result["hold_send_action_count"] > 0
    assert direct_pose_result["send_action_count"] == direct_pose_result["move_send_action_count"] + direct_pose_result["hold_send_action_count"]
    assert direct_pose_robot.sent_actions[0] == direct_pose_result["target_state"]
    assert direct_pose_result["action_to_send"] == direct_pose_result["target_state"]

    class FakeWaitingAbsolutePoseRobot:
        def __init__(self):
            self.state = {
                "shoulder_pan.pos": 1.0,
                "shoulder_lift.pos": 2.0,
                "elbow_flex.pos": 3.0,
                "wrist_flex.pos": 4.0,
                "wrist_roll.pos": 5.0,
                "gripper.pos": 6.0,
            }
            self.sent_actions = []
            self.observation_count = 0
            self.target_state: dict[str, float] | None = None

        def get_observation(self):
            self.observation_count += 1
            if self.target_state is not None and self.observation_count >= 10:
                self.state.update(self.target_state)
            return dict(self.state)

        def send_action(self, action):
            self.sent_actions.append(dict(action))
            self.target_state = dict(action)
            return dict(self.state)

    waiting_clock = {"value": 0.0}

    def fake_waiting_perf_counter():
        waiting_clock["value"] += 0.07
        return waiting_clock["value"]

    monkeypatch.setattr(so101_vlm_primitive_motion_module.time, "perf_counter", fake_waiting_perf_counter)
    monkeypatch.setattr(so101_vlm_primitive_motion_module.time, "sleep", lambda *_args, **_kwargs: None)
    waiting_robot = FakeWaitingAbsolutePoseRobot()
    waiting_result = so101_vlm_primitive_motion_module.execute_primitive_preset_motion(
        waiting_robot,
        "reach_start_pose",
        loaded["presets"]["reach_start_pose"],
        absolute_pose_duration_s=0.18,
        absolute_pose_hold_s=0.12,
        absolute_pose_control_hz=20.0,
        absolute_pose_tolerance=0.1,
        absolute_pose_wait_until_reached=True,
        absolute_pose_reach_tolerance=1.0,
        absolute_pose_max_wait_s=1.0,
    )
    assert waiting_result["execution_mode"] == "absolute_pose"
    assert waiting_result["absolute_pose_wait_until_reached"] is True
    assert waiting_result["absolute_pose_reached"] is True
    assert waiting_result["absolute_pose_reach_tolerance"] == 1.0
    assert waiting_result["absolute_pose_reach_wait_s"] > 0
    assert waiting_result["absolute_pose_abs_error_after_wait"]["elbow_flex.pos"] == 0.0
    assert waiting_result["abs_error_after"]["elbow_flex.pos"] == 0.0
    assert waiting_result["send_action_count"] > 1
    assert waiting_result["move_send_action_count"] > 0
    assert waiting_result["hold_send_action_count"] > 0

    relative_preset = {
        "repeat": 1,
        "settle_s": 0.0,
        "deltas": [{"motor": "shoulder_pan", "delta": -10.0}],
        "execution_mode": "relative_delta",
        "motor_filter": {"enabled": True},
    }
    relative_robot = FakeAbsolutePoseReplayRobot()
    relative_result = so101_vlm_primitive_motion_module.execute_primitive_preset_motion(
        relative_robot,
        "move_left_small",
        relative_preset,
        absolute_pose_send_mode="direct",
    )
    assert relative_result["execution_mode"] == "relative_delta"
    assert relative_result["absolute_pose_send_mode"] is None
    assert relative_result["absolute_pose_direct_sent"] is None
    assert relative_result["absolute_pose_duration_ignored"] is None

    print_only_output = tmp_path / "follower_pose_print_only.json"
    summary_print_only, summary_path_print_only, markdown_path_print_only = so101_vlm_primitive_motion_module.record_follower_current_pose(
        primitive_name="observe_pose",
        follower_port="/dev/cu.follower",
        output_path=print_only_output,
        print_only=True,
    )
    captured = capsys.readouterr()
    assert "target_state" in captured.out
    assert summary_print_only["print_only"] is True
    assert summary_path_print_only is None
    assert markdown_path_print_only is None
    assert not print_only_output.exists()


def test_phase24f_record_so101_leader_teleop_follower_pose(tmp_path, monkeypatch, capsys):
    assert Path("scripts/record_so101_leader_teleop_pose.py").exists()
    assert "record_so101_leader_teleop_pose.py" in Path("results/so101_lab/vlm/README.md").read_text(encoding="utf-8")

    class FakeLeaderTeleop:
        def __init__(self, config):
            self.config = config
            self.is_connected = False
            self._states = [
                {
                    "shoulder_pan.pos": 100.0,
                    "shoulder_lift.pos": 90.0,
                    "elbow_flex.pos": 80.0,
                    "wrist_flex.pos": 70.0,
                    "wrist_roll.pos": 60.0,
                    "gripper.pos": 30.0,
                },
                {
                    "shoulder_pan.pos": 102.0,
                    "shoulder_lift.pos": 88.0,
                    "elbow_flex.pos": 79.0,
                    "wrist_flex.pos": 72.0,
                    "wrist_roll.pos": 61.0,
                    "gripper.pos": 31.0,
                },
                {
                    "shoulder_pan.pos": 104.0,
                    "shoulder_lift.pos": 86.0,
                    "elbow_flex.pos": 78.0,
                    "wrist_flex.pos": 74.0,
                    "wrist_roll.pos": 62.0,
                    "gripper.pos": 32.0,
                },
            ]
            self._index = 0

        def connect(self, calibrate=False):
            del calibrate
            self.is_connected = True

        def disconnect(self):
            self.is_connected = False

        def get_action(self):
            state = self._states[min(self._index, len(self._states) - 1)]
            self._index += 1
            return dict(state)

        def send_feedback(self, feedback):
            del feedback

    class FakeFollowerTeleop:
        def __init__(self):
            self.is_connected = False
            self.state = {
                "shoulder_pan.pos": 10.0,
                "shoulder_lift.pos": 20.0,
                "elbow_flex.pos": 30.0,
                "wrist_flex.pos": 40.0,
                "wrist_roll.pos": 50.0,
                "gripper.pos": 60.0,
            }
            self.sent_actions = []

        def connect(self, calibrate=False):
            del calibrate
            self.is_connected = True

        def disconnect(self):
            self.is_connected = False

        def get_observation(self):
            return dict(self.state)

        def send_action(self, action):
            self.sent_actions.append(dict(action))
            self.state.update(action)
            return dict(self.state)

    captured: dict[str, Any] = {}

    class FakeExecutorTeleop:
        def __init__(self, *args, **kwargs):
            del args, kwargs
            self.robot = FakeFollowerTeleop()
            captured["robot"] = self.robot

        def ensure_connected(self):
            self.robot.connect()
            return self.robot

        def disconnect(self):
            self.robot.disconnect()

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "make_teleoperator_from_config", lambda config: FakeLeaderTeleop(config))
    monkeypatch.setattr(so101_vlm_primitive_motion_module, "LeRobotSOARMExecutor", FakeExecutorTeleop)
    clock = {"value": 0.0}

    def fake_perf_counter():
        clock["value"] += 0.12
        return clock["value"]

    monkeypatch.setattr(so101_vlm_primitive_motion_module.time, "perf_counter", fake_perf_counter)
    monkeypatch.setattr(so101_vlm_primitive_motion_module.time, "sleep", lambda *_args, **_kwargs: None)

    output_path = tmp_path / "leader_teleop_pose_primitives.json"
    summary, summary_path, markdown_path = so101_vlm_primitive_motion_module.record_leader_teleop_follower_pose(
        primitive_name="reach_start_pose",
        leader_port="/dev/cu.leader",
        follower_port="/dev/cu.follower",
        output_path=output_path,
        record_seconds=0.2,
        sample_hz=5.0,
        dry_run=False,
        i_understand_this_will_move_robot=True,
    )
    assert summary["execution_mode"] == "absolute_pose"
    assert summary["record_mode"] == "leader_teleop_follower_pose"
    assert summary["action_sent_samples"] > 0
    assert summary["leader_end_state"]["shoulder_pan"] == 104.0
    assert summary["follower_start_state"]["elbow_flex"] == 30.0
    assert summary["follower_end_state"]["elbow_flex"] == 79.0
    assert summary["target_state"]["elbow_flex"] == 79.0
    assert summary["warning"] == ""
    assert summary_path is not None and summary_path.exists()
    assert markdown_path is not None and markdown_path.exists()
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    entry = payload["primitives"]["reach_start_pose"]
    assert entry["execution_mode"] == "absolute_pose"
    assert entry["record_mode"] == "leader_teleop_follower_pose"
    assert entry["deltas"] == []
    assert entry["target_state"]["wrist_roll"] == 61.0
    assert entry["target_state"]["gripper"] == 31.0
    assert captured["robot"].sent_actions
    assert captured["robot"].sent_actions[0]["shoulder_pan.pos"] == 102.0
    assert captured["robot"].sent_actions[0]["gripper.pos"] == 31.0
    assert captured["robot"].state["wrist_roll.pos"] == 61.0

    loaded = so101_vlm_primitive_motion_module.load_primitive_motor_presets(output_path)
    assert loaded["presets"]["reach_start_pose"]["execution_mode"] == "absolute_pose"
    assert loaded["presets"]["reach_start_pose"]["deltas"] == []

    replay_robot = FakeFollowerTeleop()
    replay_robot.state = {
        "shoulder_pan.pos": 1.0,
        "shoulder_lift.pos": 2.0,
        "elbow_flex.pos": 3.0,
        "wrist_flex.pos": 4.0,
        "wrist_roll.pos": 5.0,
        "gripper.pos": 6.0,
    }
    replay_result = so101_vlm_primitive_motion_module.execute_primitive_preset_motion(
        replay_robot,
        "reach_start_pose",
        loaded["presets"]["reach_start_pose"],
    )
    assert replay_result["execution_mode"] == "absolute_pose"
    assert replay_robot.sent_actions[0]["elbow_flex.pos"] == 79.0
    assert replay_robot.sent_actions[0]["wrist_roll.pos"] == 61.0
    assert replay_result["target_state"]["gripper.pos"] == 31.0

    captured_stdout = capsys.readouterr().out
    assert "leader_end_state" in captured_stdout
    assert "follower_end_state" in captured_stdout
    assert "action_sent_samples" in captured_stdout

    class EmptyLeaderTeleop:
        def __init__(self, config):
            del config
            self.is_connected = False

        def connect(self, calibrate=False):
            del calibrate
            self.is_connected = True

        def disconnect(self):
            self.is_connected = False

        def get_action(self):
            return {}

    monkeypatch.setattr(so101_vlm_primitive_motion_module, "make_teleoperator_from_config", lambda config: EmptyLeaderTeleop(config))
    with pytest.raises(RuntimeError, match="Leader action was empty"):
        so101_vlm_primitive_motion_module.record_leader_teleop_follower_pose(
            primitive_name="reach_start_pose",
            leader_port="/dev/cu.leader",
            follower_port="/dev/cu.follower",
            output_path=tmp_path / "empty_action.json",
            record_seconds=0.2,
            sample_hz=5.0,
            dry_run=False,
            i_understand_this_will_move_robot=True,
        )

    with pytest.raises(ValueError, match="i-understand-this-will-move-robot"):
        so101_vlm_primitive_motion_module.record_leader_teleop_follower_pose(
            primitive_name="reach_start_pose",
            leader_port="/dev/cu.leader",
            follower_port="/dev/cu.follower",
            output_path=tmp_path / "missing_safety.json",
            record_seconds=0.2,
            sample_hz=5.0,
            dry_run=False,
            i_understand_this_will_move_robot=False,
        )


def test_smolvla_grasp_dataset_config_loads_with_safe_defaults():
    config = so101_smolvla_grasp_dataset_module.load_recording_config(
        Path("configs/so101_lab/vla_grasp_dataset/record_sponge_block_v0.json")
    )

    assert config.task == "pick up the sponge block"
    assert config.dry_run is True
    assert config.schema_check_only is True
    assert config.manual_episode_start is False
    assert config.robot["type"] == "so101_follower"
    assert config.teleop["type"] == "so101_leader"


def test_smolvla_grasp_dataset_schema_report_contains_required_fields():
    config = so101_smolvla_grasp_dataset_module.load_recording_config(
        Path("configs/so101_lab/vla_grasp_dataset/record_sponge_block_v0.json")
    )
    robot, teleop = so101_smolvla_grasp_dataset_module.instantiate_runtime_objects(config)
    report = so101_smolvla_grasp_dataset_module.build_schema_report(config, robot, teleop)

    assert "overhead" in report["camera_keys"]
    assert "wrist" in report["camera_keys"]
    assert report["state_dim"] == 6
    assert report["action_dim"] == 6
    assert report["smolvla_finetuning_compatibility"]["compatible"] is True
    assert "observation.images.wrist" in report["dataset_features"]
    assert "observation.images.overhead" in report["dataset_features"]
    assert report["would_connect_to_robot_if_not_dry_run"] is False


def test_check_smolvla_dataset_schema_writes_reports(tmp_path):
    output_json = tmp_path / "schema_report.json"
    output_md = tmp_path / "schema_report.md"

    exit_code = check_so101_smolvla_dataset_schema_module.main(
        [
            "--config_path",
            "configs/so101_lab/vla_grasp_dataset/record_sponge_block_v0.json",
            "--output_json",
            str(output_json),
            "--output_md",
            str(output_md),
        ]
    )

    assert exit_code == 0
    assert output_json.exists()
    assert output_md.exists()
    payload = json.loads(output_json.read_text(encoding="utf-8"))
    assert payload["smolvla_finetuning_compatibility"]["compatible"] is True
    assert "`wrist` / `overhead`" in output_md.read_text(encoding="utf-8")


def test_record_smolvla_grasp_dataset_help_parser_supports_safe_flags():
    parser = so101_smolvla_grasp_dataset_module.build_recording_parser()
    args = parser.parse_args(
        ["--dry_run", "true", "--schema_check_only", "true", "--manual_episode_start", "true"]
    )

    assert args.dry_run is True
    assert args.schema_check_only is True
    assert args.manual_episode_start is True
    assert record_so101_smolvla_grasp_dataset_module.main is not None


def test_smolvla_manual_episode_start_records_multiple_episodes_with_prompts(tmp_path, monkeypatch, capsys):
    config = so101_smolvla_grasp_dataset_module.SO101SmolVLARecordingConfig(
        config_name="mock_manual_recording",
        task="pick up the sponge block",
        dataset_root=str(tmp_path / "dataset"),
        dataset_repo_id="test/mock-smolvla-manual",
        fps=10,
        max_episodes=2,
        episode_time_s=1,
        use_videos=False,
        dry_run=False,
        schema_check_only=False,
        manual_episode_start=True,
        robot={"type": "mock_robot", "n_motors": 6, "random_values": False, "static_values": [0.0] * 6},
        teleop={"type": "mock_teleop", "n_motors": 6, "random_values": False, "static_values": [0.0] * 6},
        notes=[],
    )

    class _Listener:
        def stop(self):
            return None

    monkeypatch.setattr(
        "builtins.input",
        lambda prompt="": (print(prompt, end=""), "")[1],
    )
    sleep_calls: list[float] = []
    monkeypatch.setattr(so101_smolvla_grasp_dataset_module.time, "sleep", lambda value: sleep_calls.append(value))
    monkeypatch.setattr(so101_smolvla_grasp_dataset_module, "managed_local_zmq_workers", lambda *_args, **_kwargs: nullcontext({}))
    monkeypatch.setattr(
        "lerobot.common.control_utils.init_keyboard_listener",
        lambda: (_Listener(), {"stop_recording": False, "rerecord_episode": False, "exit_early": False}),
    )
    monkeypatch.setattr("lerobot.utils.utils.log_say", lambda *_args, **_kwargs: None)

    def fake_record_loop(**kwargs):
        kwargs["dataset"].add_frame(
            {
                "observation.state": np.zeros((6,), dtype=np.float32),
                "action": np.zeros((6,), dtype=np.float32),
                "task": kwargs["single_task"],
            }
        )

    monkeypatch.setattr(so101_smolvla_grasp_dataset_module, "record_loop", fake_record_loop)

    result = so101_smolvla_grasp_dataset_module.run_recording(config)

    assert result["recorded_episodes"] == 2
    assert sleep_calls == [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]

    dataset = so101_smolvla_grasp_dataset_module.LeRobotDataset(
        config.dataset_repo_id,
        root=config.dataset_root,
        download_videos=False,
    )
    assert dataset.num_episodes == 2
    assert dataset.num_frames == 2

    output = capsys.readouterr().out
    assert "=== Episode 1/2 ===" in output
    assert "Press ENTER to start recording episode 1." in output
    assert "Recording episode 1/2 for 1.0 seconds..." in output
    assert "Finished episode 1/2." in output
    assert "=== Episode 2/2 ===" in output


def test_smolvla_manual_episode_start_shutdown_ignores_disconnect_errors(tmp_path, monkeypatch):
    config = so101_smolvla_grasp_dataset_module.SO101SmolVLARecordingConfig(
        config_name="mock_manual_disconnect_warning",
        task="pick up the sponge block",
        dataset_root=str(tmp_path / "dataset"),
        dataset_repo_id="test/mock-smolvla-disconnect-warning",
        fps=10,
        max_episodes=1,
        episode_time_s=1,
        use_videos=False,
        dry_run=False,
        schema_check_only=False,
        manual_episode_start=True,
        robot={"type": "mock_robot", "n_motors": 6, "random_values": False, "static_values": [0.0] * 6},
        teleop={"type": "mock_teleop", "n_motors": 6, "random_values": False, "static_values": [0.0] * 6},
        notes=[],
    )

    robot, teleop = so101_smolvla_grasp_dataset_module.instantiate_runtime_objects(config)

    def _boom():
        raise RuntimeError("torque disable error")

    monkeypatch.setattr(robot, "disconnect", _boom)
    monkeypatch.setattr(teleop, "disconnect", _boom)
    monkeypatch.setattr(
        so101_smolvla_grasp_dataset_module,
        "instantiate_runtime_objects",
        lambda _config: (robot, teleop),
    )
    monkeypatch.setattr(
        "builtins.input",
        lambda prompt="": (print(prompt, end=""), "")[1],
    )
    monkeypatch.setattr(so101_smolvla_grasp_dataset_module.time, "sleep", lambda _value: None)
    monkeypatch.setattr(so101_smolvla_grasp_dataset_module, "managed_local_zmq_workers", lambda *_args, **_kwargs: nullcontext({}))

    class _Listener:
        def stop(self):
            return None

    monkeypatch.setattr(
        "lerobot.common.control_utils.init_keyboard_listener",
        lambda: (_Listener(), {"stop_recording": False, "rerecord_episode": False, "exit_early": False}),
    )
    monkeypatch.setattr("lerobot.utils.utils.log_say", lambda *_args, **_kwargs: None)

    def fake_record_loop(**kwargs):
        kwargs["dataset"].add_frame(
            {
                "observation.state": np.zeros((6,), dtype=np.float32),
                "action": np.zeros((6,), dtype=np.float32),
                "task": kwargs["single_task"],
            }
        )

    monkeypatch.setattr(so101_smolvla_grasp_dataset_module, "record_loop", fake_record_loop)

    result = so101_smolvla_grasp_dataset_module.run_recording(config)

    assert result["recorded_episodes"] == 1
