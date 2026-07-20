#!/usr/bin/env python

from __future__ import annotations

import csv
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from lerobot.research.robot_real import run_robot_vlm_demo
from lerobot.research.route_candidates import parse_hidden_object_action_output
from lerobot.research.robot_safety import (
    count_safe_motion_calibration_rows,
    find_safe_motion_calibration_row,
    map_hidden_action_to_primitives,
    validate_hidden_action_execution,
)
from lerobot.research.task_points import build_task_points_config, save_task_points_config
from lerobot.research.vlm_prompts import build_hidden_object_action_system_prompt


def _make_scene(path: Path, *, occluded: bool = False) -> None:
    image = Image.new("RGB", (640, 480), color=(236, 239, 241))
    for x in range(80, 560):
        for y in range(360, 430):
            image.putpixel((x, y), (214, 205, 190))
    if not occluded:
        for dx in range(-24, 25):
            for dy in range(-6, 7):
                image.putpixel((282 + dx, 230 + dy), (35, 95, 210))
    else:
        for dx in range(-90, 91):
            for dy in range(-36, 37):
                image.putpixel((300 + dx, 240 + dy), (200, 214, 220))
    image.save(path)


def _args(tmp_path: Path, **overrides) -> Namespace:
    base = dict(
        model="qwen2.5:7b",
        task_instruction="ペンを掴め",
        condition="memory_guided_route_candidates",
        selection_mode="hidden_object_action",
        robot_backend="dryrun",
        camera_backend="dummy",
        camera_index=1,
        camera_role="overhead",
        camera_config=str(tmp_path / "camera_config.json"),
        observation_source="image_file",
        input_image="",
        task_points_config="",
        target_x=None,
        target_y=None,
        target_norm_x=None,
        target_norm_y=None,
        route_start_norm_x=0.50,
        route_start_norm_y=0.88,
        memory_presentation="none",
        memory_marker_type="point",
        candidate_goal_mode="fixed",
        use_object_memory="false",
        update_object_memory="false",
        dry_run_vlm="false",
        object_memory_path=str(tmp_path / "object_memory.jsonl"),
        object_memory_confidence=1.0,
        object_memory_note="",
        visibility_state="visible",
        occluder_type="unknown",
        execute_hidden_action="false",
        allow_remove_occluder="false",
        allow_search_motion="false",
        max_primitive_actions=3,
        enable_robot=False,
        robot_port=None,
        robot_id="so101_route_demo",
        robot_type="so101_follower",
        robot_calibration_dir="",
        calibrate_on_connect="false",
        speed="low",
        max_actions=1,
        max_route_actions=5,
        forced_action="",
        forced_route="",
        forced_hidden_target_id="",
        forced_hidden_action_type="",
        require_confirmation="false",
        require_calibration="false",
        calibration_csv=str(tmp_path / "calibration.csv"),
        print_calibration_info="false",
        ask_operator_feedback="false",
        scenario="memory_detour_5x5",
        ollama_endpoint="http://example.invalid/api/chat",
        json_mode="true",
        min_confidence=0.0,
        out_dir=tmp_path / "hidden_action_demo",
    )
    base.update(overrides)
    return Namespace(**base)


def test_parse_hidden_object_action_output_supports_primary_and_compat_fields():
    target_id, action_type, valid, _, error = parse_hidden_object_action_output(
        '{"target_id":"M","action_type":"search_memory_region"}'
    )
    assert (target_id, action_type, valid, error) == ("M", "search_memory_region", True, "")

    target_id, action_type, valid, _, error = parse_hidden_object_action_output(
        '{"target":"unknown","action":"ask_for_observation"}'
    )
    assert (target_id, action_type, valid, error) == ("unknown", "ask_for_observation", True, "")


def test_hidden_object_action_prompt_mentions_markers_and_json_only_output():
    prompt = build_hidden_object_action_system_prompt(memory_presentation="visual", memory_marker_type="occlusion")
    assert "T marks a currently visible target." in prompt
    assert "M marks the remembered location of the target object from a previous observation." in prompt
    assert "An occlusion marker means the target may be under or behind an occluder." in prompt
    assert "Return JSON only." in prompt
    assert '{"target_id":"M","action_type":"remove_occluder"}' in prompt


def test_hidden_object_action_prompt_ablation_modes_change_guidance():
    minimal_prompt = build_hidden_object_action_system_prompt(
        memory_presentation="visual",
        memory_marker_type="uncertainty",
        prompt_ablation_mode="minimal",
    )
    schema_prompt = build_hidden_object_action_system_prompt(
        memory_presentation="visual",
        memory_marker_type="occlusion",
        prompt_ablation_mode="schema_only",
    )
    assert "prefer search_memory_region" not in minimal_prompt
    assert "Use it when choosing whether to approach or search the remembered area." not in minimal_prompt
    assert "Allowed target_id values: T, M, unknown." in schema_prompt
    assert "T marks a currently visible target." not in schema_prompt


def test_hidden_object_action_mode_records_target_and_action_in_csv(tmp_path: Path, monkeypatch):
    visible_image = tmp_path / "pen_visible.png"
    _make_scene(visible_image, occluded=False)
    points_path = save_task_points_config(
        tmp_path / "points.json",
        build_task_points_config(
            camera_role="overhead",
            task_instruction="ペンを掴め",
            image_size=(640, 480),
            route_start_xy=(150, 410),
            target_xy=(282, 230),
        ),
    )

    class _StubPolicy:
        def __init__(self, *args, **kwargs):
            pass

        def select_action_from_image(self, prompt_text: str, image_path: str):
            return SimpleNamespace(
                llm_output='{"target_id":"T","action_type":"approach_visible_target"}',
                parsed_action="invalid",
                error_message="",
            )

    monkeypatch.setattr("lerobot.research.robot_real.OllamaVLMActionPolicy", _StubPolicy)
    csv_path = run_robot_vlm_demo(
        _args(
            tmp_path,
            input_image=str(visible_image),
            task_points_config=str(points_path),
        )
    )
    row = next(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    assert row["selection_mode"] == "hidden_object_action"
    assert row["selected_target_id"] == "T"
    assert row["selected_action_type"] == "approach_visible_target"
    assert row["hidden_action_valid"] in {"True", "true", "1"}
    assert row["intended_primitive_actions"] == "forward"
    assert row["executed_actions"] == ""
    assert row["execution_result"] == "log_only"
    assert Path(row["prompt_path"]).is_file()
    assert Path(row["response_path"]).is_file()


def test_hidden_object_action_invalid_json_clears_selection_and_hides_route_legend(tmp_path: Path, monkeypatch):
    occluded_image = tmp_path / "pen_occluded.png"
    _make_scene(occluded_image, occluded=True)

    class _StubPolicy:
        def __init__(self, *args, **kwargs):
            pass

        def select_action_from_image(self, prompt_text: str, image_path: str):
            return SimpleNamespace(
                llm_output="not-json",
                parsed_action="invalid",
                error_message="",
            )

    monkeypatch.setattr("lerobot.research.robot_real.OllamaVLMActionPolicy", _StubPolicy)
    csv_path = run_robot_vlm_demo(
        _args(
            tmp_path,
            input_image=str(occluded_image),
            memory_presentation="visual",
            memory_marker_type="uncertainty",
            use_object_memory="false",
            visibility_state="occluded",
            target_norm_x=None,
            target_norm_y=None,
        )
    )
    row = next(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    assert row["hidden_action_valid"] in {"False", "false", "0"}
    assert row["selected_target_id"] == ""
    assert row["selected_action_type"] == ""
    assert row["annotation_types"] == "route_start_marker"
    assert "legend" not in row["annotation_types"]
    assert "route_polyline" not in row["annotation_types"]


def test_hidden_action_mapping_and_default_safety_blocks():
    assert map_hidden_action_to_primitives("ask_for_observation") == ["stop"]
    assert map_hidden_action_to_primitives("search_memory_region") == ["left", "right", "stop"]
    assert map_hidden_action_to_primitives("remove_occluder") == ["manual_remove_occluder"]

    intended, executable, valid, reason, safe_rows = validate_hidden_action_execution(
        selected_target_id="M",
        selected_action_type="remove_occluder",
        execute_hidden_action=True,
        allow_remove_occluder=False,
        allow_search_motion=False,
        robot_calibration_loaded=True,
        require_calibration=False,
        calibration_csv="unused.csv",
        max_primitive_count=3,
    )
    assert intended == ["manual_remove_occluder"]
    assert executable == []
    assert valid is False
    assert "disabled by default" in reason
    assert safe_rows == 0


def test_hidden_action_requires_calibration_for_forward_motion(tmp_path: Path):
    intended, executable, valid, reason, safe_rows = validate_hidden_action_execution(
        selected_target_id="M",
        selected_action_type="approach_memory_target",
        execute_hidden_action=True,
        allow_remove_occluder=False,
        allow_search_motion=False,
        robot_calibration_loaded=True,
        require_calibration=True,
        calibration_csv=tmp_path / "missing.csv",
        max_primitive_count=3,
    )
    assert intended == ["forward"]
    assert executable == ["forward"]
    assert valid is False
    assert "Calibration CSV was not found" in reason
    assert safe_rows == 0


def test_hidden_action_blocks_forward_when_robot_motor_calibration_is_missing():
    intended, executable, valid, reason, safe_rows = validate_hidden_action_execution(
        selected_target_id="M",
        selected_action_type="approach_memory_target",
        execute_hidden_action=True,
        allow_remove_occluder=False,
        allow_search_motion=False,
        robot_calibration_loaded=False,
        require_calibration=False,
        calibration_csv="unused.csv",
        max_primitive_count=1,
    )
    assert intended == ["forward"]
    assert executable == ["forward"]
    assert valid is False
    assert "motor calibration is not loaded" in reason
    assert safe_rows == 0


def test_hidden_action_allows_stop_without_robot_motor_calibration():
    intended, executable, valid, reason, safe_rows = validate_hidden_action_execution(
        selected_target_id="unknown",
        selected_action_type="ask_for_observation",
        execute_hidden_action=True,
        allow_remove_occluder=False,
        allow_search_motion=False,
        robot_calibration_loaded=False,
        require_calibration=False,
        calibration_csv="unused.csv",
        max_primitive_count=1,
    )
    assert intended == ["stop"]
    assert executable == ["stop"]
    assert valid is True
    assert reason == ""
    assert safe_rows == 0


def test_hidden_action_allows_forward_only_with_safe_motion_calibration_row(tmp_path: Path):
    calibration_csv = tmp_path / "forward.csv"
    calibration_csv.write_text(
        "action,repeat_count,speed,operator_visible,operator_intended_direction,operator_safe\n"
        "forward,1,low,true,true,true\n",
        encoding="utf-8",
    )
    intended, executable, valid, reason, safe_rows = validate_hidden_action_execution(
        selected_target_id="M",
        selected_action_type="approach_memory_target",
        execute_hidden_action=True,
        allow_remove_occluder=False,
        allow_search_motion=False,
        robot_calibration_loaded=True,
        require_calibration=True,
        calibration_csv=calibration_csv,
        max_primitive_count=1,
    )
    assert intended == ["forward"]
    assert executable == ["forward"]
    assert valid is True
    assert reason == ""
    assert safe_rows == 1


def test_repeat_count_specific_safe_row_lookup(tmp_path: Path):
    calibration_csv = tmp_path / "forward_multi.csv"
    calibration_csv.write_text(
        "action,repeat_count,speed,operator_visible,operator_intended_direction,operator_safe\n"
        "forward,1,low,false,true,true\n"
        "forward,2,low,true,true,true\n"
        "forward,3,low,true,false,true\n",
        encoding="utf-8",
    )
    assert find_safe_motion_calibration_row("forward", calibration_csv, speed="low", repeat_count=1) is None
    safe_x2 = find_safe_motion_calibration_row("forward", calibration_csv, speed="low", repeat_count=2)
    assert safe_x2 is not None
    assert safe_x2["repeat_count"] == "2"
    assert count_safe_motion_calibration_rows("forward", calibration_csv, speed="low", repeat_count=2) == 1


def test_repeat_count_safe_row_false_when_visibility_or_direction_or_safety_is_false(tmp_path: Path):
    calibration_csv = tmp_path / "forward_bad.csv"
    calibration_csv.write_text(
        "action,repeat_count,speed,operator_visible,operator_intended_direction,operator_safe\n"
        "forward,1,low,false,true,true\n"
        "forward,2,low,true,false,true\n"
        "forward,3,low,true,true,false\n",
        encoding="utf-8",
    )
    assert find_safe_motion_calibration_row("forward", calibration_csv, speed="low", repeat_count=1) is None
    assert find_safe_motion_calibration_row("forward", calibration_csv, speed="low", repeat_count=2) is None
    assert find_safe_motion_calibration_row("forward", calibration_csv, speed="low", repeat_count=3) is None


def test_execute_hidden_action_false_logs_without_sending_real_action(tmp_path: Path, monkeypatch):
    occluded_image = tmp_path / "pen_occluded.png"
    _make_scene(occluded_image, occluded=True)

    class _StubPolicy:
        def __init__(self, *args, **kwargs):
            pass

        def select_action_from_image(self, prompt_text: str, image_path: str):
            return SimpleNamespace(
                llm_output='{"target_id":"unknown","action_type":"ask_for_observation"}',
                parsed_action="invalid",
                error_message="",
            )

    class _FakeExecutor:
        def __init__(self, *args, **kwargs):
            self.robot = SimpleNamespace(is_connected=True)

        def execute(self, action: str):
            raise AssertionError("execute should not be called when execute_hidden_action=false")

    monkeypatch.setattr("lerobot.research.robot_real.OllamaVLMActionPolicy", _StubPolicy)
    monkeypatch.setattr("lerobot.research.robot_real.LeRobotSOARMExecutor", _FakeExecutor)
    csv_path = run_robot_vlm_demo(
        _args(
            tmp_path,
            robot_backend="lerobot",
            enable_robot=True,
            robot_port="/dev/cu.fake",
            input_image=str(occluded_image),
            visibility_state="occluded",
            use_object_memory="false",
            execute_hidden_action="false",
            require_confirmation="true",
        )
    )
    row = next(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    assert row["selected_action_type"] == "ask_for_observation"
    assert row["intended_primitive_actions"] == "stop"
    assert row["executed_primitive_actions"] == ""
    assert row["execution_result"] == "log_only"
    assert row["connected"] in {"True", "true", "1"}


def test_forced_hidden_action_execution_requires_confirmation_and_motion_calibration(tmp_path: Path, monkeypatch):
    occluded_image = tmp_path / "pen_occluded.png"
    _make_scene(occluded_image, occluded=True)
    calibration_csv = tmp_path / "forward.csv"
    calibration_csv.write_text(
        "action,repeat_count,speed,operator_visible,operator_intended_direction,operator_safe\n"
        "forward,1,low,true,true,true\n",
        encoding="utf-8",
    )

    class _FakeExecutor:
        def __init__(self, *args, **kwargs):
            self.robot = SimpleNamespace(
                is_connected=True,
                calibration={"motor": {"id": 1}},
                calibration_dir=tmp_path / "robot_calibration",
                calibration_fpath=(tmp_path / "robot_calibration" / "so101_route_demo.json"),
            )

        def execute(self, action: str):
            raise AssertionError("execute should be blocked without confirmation safeguards")

    monkeypatch.setattr("lerobot.research.robot_real.LeRobotSOARMExecutor", _FakeExecutor)
    csv_path = run_robot_vlm_demo(
        _args(
            tmp_path,
            robot_backend="lerobot",
            enable_robot=True,
            robot_port="/dev/cu.fake",
            input_image=str(occluded_image),
            visibility_state="occluded",
            use_object_memory="false",
            forced_hidden_target_id="M",
            forced_hidden_action_type="approach_memory_target",
            execute_hidden_action="true",
            require_confirmation="false",
            require_calibration="true",
            max_primitive_actions=1,
            calibration_csv=str(calibration_csv),
        )
    )
    row = next(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    assert row["selected_action_type"] == "approach_memory_target"
    assert row["safety_passed"] in {"False", "false", "0"}
    assert "requires require_confirmation=true" in row["safety_block_reason"]


def test_safe_x2_row_resolves_approach_memory_target_to_forward_x2(tmp_path: Path, monkeypatch):
    occluded_image = tmp_path / "pen_occluded.png"
    _make_scene(occluded_image, occluded=True)
    calibration_csv = tmp_path / "forward_x2.csv"
    calibration_csv.write_text(
        "action,repeat_count,speed,operator_visible,operator_intended_direction,operator_safe\n"
        "forward,2,low,true,true,true\n",
        encoding="utf-8",
    )

    class _FakeExecutor:
        def __init__(self, *args, **kwargs):
            self.robot = SimpleNamespace(
                is_connected=True,
                calibration={"motor": {"id": 1}},
                calibration_dir=tmp_path / "robot_calibration",
                calibration_fpath=(tmp_path / "robot_calibration" / "so101_route_demo.json"),
            )

        def execute(self, action: str):
            raise AssertionError("execute should not be called in log-only mode")

    monkeypatch.setattr("lerobot.research.robot_real.LeRobotSOARMExecutor", _FakeExecutor)
    csv_path = run_robot_vlm_demo(
        _args(
            tmp_path,
            robot_backend="lerobot",
            enable_robot=True,
            robot_port="/dev/cu.fake",
            input_image=str(occluded_image),
            visibility_state="occluded",
            use_object_memory="false",
            forced_hidden_target_id="M",
            forced_hidden_action_type="approach_memory_target",
            execute_hidden_action="false",
            require_confirmation="true",
            require_calibration="true",
            max_primitive_actions=1,
            calibration_csv=str(calibration_csv),
        )
    )
    row = next(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    assert row["intended_primitive_actions"] == "forward"
    assert row["intended_primitive_repeat_count"] == "2"
    assert row["motion_calibration_selected_repeat_count"] == "2"
    assert row["execution_result"] == "log_only"


def test_safe_x3_row_resolves_approach_memory_target_to_forward_x3(tmp_path: Path, monkeypatch):
    occluded_image = tmp_path / "pen_occluded.png"
    _make_scene(occluded_image, occluded=True)
    calibration_csv = tmp_path / "forward_x3.csv"
    calibration_csv.write_text(
        "action,repeat_count,speed,operator_visible,operator_intended_direction,operator_safe\n"
        "forward,3,low,true,true,true\n",
        encoding="utf-8",
    )

    class _FakeExecutor:
        def __init__(self, *args, **kwargs):
            self.robot = SimpleNamespace(
                is_connected=True,
                calibration={"motor": {"id": 1}},
                calibration_dir=tmp_path / "robot_calibration",
                calibration_fpath=(tmp_path / "robot_calibration" / "so101_route_demo.json"),
            )

        def execute(self, action: str):
            raise AssertionError("execute should not be called in log-only mode")

    monkeypatch.setattr("lerobot.research.robot_real.LeRobotSOARMExecutor", _FakeExecutor)
    csv_path = run_robot_vlm_demo(
        _args(
            tmp_path,
            robot_backend="lerobot",
            enable_robot=True,
            robot_port="/dev/cu.fake",
            input_image=str(occluded_image),
            visibility_state="occluded",
            use_object_memory="false",
            forced_hidden_target_id="M",
            forced_hidden_action_type="approach_memory_target",
            execute_hidden_action="false",
            require_confirmation="true",
            require_calibration="true",
            max_primitive_actions=1,
            calibration_csv=str(calibration_csv),
        )
    )
    row = next(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    assert row["intended_primitive_actions"] == "forward"
    assert row["intended_primitive_repeat_count"] == "3"
    assert row["motion_calibration_selected_repeat_count"] == "3"


def test_forced_approach_execution_saves_hidden_action_before_after_images(tmp_path: Path, monkeypatch):
    occluded_image = tmp_path / "pen_occluded.png"
    _make_scene(occluded_image, occluded=True)
    calibration_csv = tmp_path / "forward_x1.csv"
    calibration_csv.write_text(
        "action,repeat_count,speed,operator_visible,operator_intended_direction,operator_safe\n"
        "forward,1,low,true,true,true\n",
        encoding="utf-8",
    )
    executed: list[str] = []

    class _FakeExecutor:
        def __init__(self, *args, **kwargs):
            self.robot = SimpleNamespace(
                is_connected=True,
                calibration={"motor": {"id": 1}},
                calibration_dir=tmp_path / "robot_calibration",
                calibration_fpath=(tmp_path / "robot_calibration" / "so101_route_demo.json"),
            )

        def execute(self, action: str):
            executed.append(action)
            return f"executed:{action}"

    monkeypatch.setattr("lerobot.research.robot_real.LeRobotSOARMExecutor", _FakeExecutor)
    monkeypatch.setattr("lerobot.research.robot_real._read_yes_no", lambda prompt: True)
    monkeypatch.setattr("lerobot.research.robot_real._read_operator_feedback", lambda enabled: (True, True, True, "ok"))
    monkeypatch.setattr("lerobot.research.robot_real.sys.stdin", SimpleNamespace(isatty=lambda: True))
    csv_path = run_robot_vlm_demo(
        _args(
            tmp_path,
            robot_backend="lerobot",
            enable_robot=True,
            robot_port="/dev/cu.fake",
            input_image=str(occluded_image),
            visibility_state="occluded",
            use_object_memory="false",
            forced_hidden_target_id="M",
            forced_hidden_action_type="approach_memory_target",
            execute_hidden_action="true",
            require_confirmation="true",
            require_calibration="true",
            max_primitive_actions=1,
            calibration_csv=str(calibration_csv),
        )
    )
    row = next(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    assert executed == ["forward"]
    assert Path(row["hidden_action_before_image_path"]).is_file()
    assert Path(row["hidden_action_after_image_path"]).is_file()
    assert Path(row["hidden_action_side_by_side_path"]).is_file()
    assert Path(row["hidden_action_diff_path"]).is_file()


def test_robot_port_missing_raises_clear_error():
    with pytest.raises(RuntimeError, match="robot port|A robot port is required"):
        from lerobot.research.robot_runtime import LeRobotSOARMExecutor

        executor = LeRobotSOARMExecutor(enable_robot=True, connect_robot=False, robot_port=None)
        executor._build_robot()


def test_camera_unavailable_avoids_building_camera_backend(tmp_path: Path, monkeypatch):
    visible_image = tmp_path / "pen_visible.png"
    _make_scene(visible_image, occluded=False)

    def _fail_build_camera(*args, **kwargs):
        raise AssertionError("build_camera should not be called when camera-unavailable=true and an input image is provided")

    monkeypatch.setattr("lerobot.research.robot_real.build_camera", _fail_build_camera)
    monkeypatch.setattr(
        "lerobot.research.robot_real.OllamaVLMActionPolicy",
        lambda *args, **kwargs: SimpleNamespace(
            select_action_from_image=lambda prompt_text, image_path: SimpleNamespace(
                llm_output='{"target_id":"unknown","action_type":"ask_for_observation"}',
                parsed_action="invalid",
                error_message="",
            )
        ),
    )
    csv_path = run_robot_vlm_demo(
        _args(
            tmp_path,
            observation_source="camera",
            input_image=str(visible_image),
            camera_unavailable="true",
            visibility_state="occluded",
        )
    )
    row = next(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    assert row["observation_source"] == "image_file"
