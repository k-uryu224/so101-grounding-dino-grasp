#!/usr/bin/env python

from __future__ import annotations

import csv
import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from lerobot.research.object_memory import (
    ObjectMemoryRecord,
    append_object_memory,
    extract_target_object,
    find_latest_object_memory,
    load_object_memory,
)
from lerobot.research.robot_camera import OpenCVCameraCapture
from lerobot.research.robot_runtime import LeRobotSOARMExecutor
from lerobot.research.robot_real import (
    _collect_robot_calibration_info,
    build_macro_route_candidates_for_goal,
    run_robot_connection_check,
    run_robot_motion_calibration,
    run_robot_vlm_demo,
    scan_cameras,
)
from lerobot.research.vlm_prompts import build_vlm_route_system_prompt


class _FakeVideoCapture:
    calls: list[int] = []

    def __init__(self, index):
        self.index = index
        self.opened = index == 1
        _FakeVideoCapture.calls.append(index)

    def isOpened(self):
        return self.opened

    def read(self):
        if not self.opened:
            return False, None
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        frame[:, :, 1] = 255
        return True, frame

    def get(self, prop):
        if prop == _FakeCv2.CAP_PROP_FPS:
            return 30.0
        return 0.0

    def release(self):
        return None


class _FakeCv2:
    CAP_PROP_FPS = 5
    VideoCapture = _FakeVideoCapture

    @staticmethod
    def imwrite(path, frame):
        Path(path).write_bytes(b"fake-image")
        return True


def _robot_demo_args(tmp_path: Path, **overrides):
    base = dict(
        model="gemma4:latest",
        condition="memory_guided_route_candidates",
        selection_mode="route",
        robot_backend="dryrun",
        camera_backend="dummy",
        camera_index=1,
        camera_role="overhead",
        camera_config=str(tmp_path / "camera_config.json"),
        observation_source="camera",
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
        task_instruction="ペンを掴め",
        target_x=None,
        target_y=None,
        target_norm_x=None,
        target_norm_y=None,
        route_start_norm_x=0.50,
        route_start_norm_y=0.88,
        memory_presentation="none",
        memory_marker_type="point",
        candidate_goal_mode="memory_target",
        use_object_memory="false",
        update_object_memory="false",
        object_memory_path=str(tmp_path / "object_memory.jsonl"),
        object_memory_confidence=1.0,
        object_memory_note="",
        visibility_state="visible",
        occluder_type="unknown",
        out_dir=tmp_path / "robot_demo",
    )
    base.update(overrides)
    return Namespace(**base)


def _make_scene(path: Path, *, occluded: bool = False):
    image = Image.new("RGB", (640, 480), color=(236, 239, 241))
    for x in range(80, 560):
        image.putpixel((x, 360), (214, 205, 190))
        image.putpixel((x, 361), (214, 205, 190))
    if not occluded:
        for dx in range(-24, 25):
            for dy in range(-6, 7):
                image.putpixel((280 + dx, 230 + dy), (35, 95, 210))
    else:
        for dx in range(-90, 91):
            for dy in range(-36, 37):
                image.putpixel((300 + dx, 240 + dy), (200, 214, 220))
    image.save(path)


def test_scan_cameras_saves_csv(tmp_path: Path, monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", _FakeCv2)
    csv_path = scan_cameras(2, True, tmp_path / "camera_scan")
    assert csv_path.is_file()
    rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    assert rows
    assert any(row["camera_index"] == "1" and row["read_success"] in {"True", "true", "1"} for row in rows)


def test_opencv_camera_capture_uses_device_index_1(tmp_path: Path, monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", _FakeCv2)
    _FakeVideoCapture.calls.clear()
    camera = OpenCVCameraCapture(device_index=1, camera_role="overhead")
    output = camera.capture(str(tmp_path / "capture.png"))
    assert Path(output).is_file()
    assert _FakeVideoCapture.calls[-1] == 1


def test_run_robot_vlm_demo_forced_action_stop_dry_run(tmp_path: Path):
    csv_path = run_robot_vlm_demo(_robot_demo_args(tmp_path, selection_mode="action", forced_action="stop", max_actions=1))
    row = next(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    assert row["selection_mode"] == "action"
    assert row["forced_action"] == "stop"
    assert row["executed_actions"] == "stop"


def test_run_robot_vlm_demo_forced_action_forward_dry_run(tmp_path: Path):
    csv_path = run_robot_vlm_demo(_robot_demo_args(tmp_path, selection_mode="action", forced_action="forward", max_actions=1))
    row = next(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    assert row["forced_action"] == "forward"
    assert row["executed_actions"] == "forward"


def test_run_robot_vlm_demo_forced_route_b_converts_to_actions(tmp_path: Path):
    csv_path = run_robot_vlm_demo(_robot_demo_args(tmp_path, forced_route="B"))
    row = next(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    assert row["selected_route_id"] == "B"
    assert row["selected_route_name"] == "detour_right"
    assert row["selected_route_actions"] == "right|right|forward|forward|left"
    assert row["executed_actions"] == "right|right|forward|forward|left"
    assert row["route_selection_valid"] in {"True", "true", "1"}
    assert row["safety_passed"] in {"True", "true", "1"}


def test_forced_route_b_fails_when_max_route_actions_too_small(tmp_path: Path):
    csv_path = run_robot_vlm_demo(_robot_demo_args(tmp_path, forced_route="B", max_route_actions=4))
    row = next(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    assert row["safety_passed"] in {"False", "false", "0"}
    assert "max-route-actions" in row["error_message"]


def test_observation_source_camera_creates_raw_and_annotated_images(tmp_path: Path):
    csv_path = run_robot_vlm_demo(_robot_demo_args(tmp_path, forced_route="A", observation_source="camera"))
    row = next(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    assert row["observation_source"] == "camera"
    assert Path(row["raw_image_path"]).is_file()
    assert Path(row["annotated_image_path"]).is_file()


def test_observation_source_image_file_creates_overlay(tmp_path: Path):
    input_image = tmp_path / "input.png"
    Image.new("RGB", (320, 180), color=(240, 240, 240)).save(input_image)
    csv_path = run_robot_vlm_demo(
        _robot_demo_args(
            tmp_path,
            forced_route="B",
            observation_source="image_file",
            input_image=str(input_image),
        )
    )
    row = next(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    assert row["observation_source"] == "image_file"
    assert Path(row["raw_image_path"]).is_file()
    assert Path(row["annotated_image_path"]).is_file()
    assert row["selected_route_actions"] == "right|right|forward|forward|left"


def test_memory_guided_route_overlay_contains_nonempty_annotations(tmp_path: Path):
    csv_path = run_robot_vlm_demo(_robot_demo_args(tmp_path, forced_route="B", condition="memory_guided_route_candidates"))
    row = next(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    raw_bytes = Path(row["raw_image_path"]).read_bytes()
    annotated_bytes = Path(row["annotated_image_path"]).read_bytes()
    assert raw_bytes != annotated_bytes
    assert row["annotated_image_path"].endswith(".png")


def test_robot_backend_dryrun_does_not_instantiate_real_executor(tmp_path: Path, monkeypatch):
    def _boom(*args, **kwargs):
        raise AssertionError("real executor should not be instantiated")

    monkeypatch.setattr("lerobot.research.robot_real.LeRobotSOARMExecutor", _boom)
    csv_path = run_robot_vlm_demo(_robot_demo_args(tmp_path, forced_action="stop", robot_backend="dryrun"))
    assert csv_path.is_file()


def test_robot_backend_lerobot_without_enable_robot_stays_non_hardware(tmp_path: Path, monkeypatch):
    def _boom(*args, **kwargs):
        raise AssertionError("real executor should not be instantiated when enable_robot is false")

    monkeypatch.setattr("lerobot.research.robot_real.LeRobotSOARMExecutor", _boom)
    csv_path = run_robot_vlm_demo(_robot_demo_args(tmp_path, forced_action="stop", robot_backend="lerobot", enable_robot=False))
    row = next(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    assert row["dry_run"] in {"True", "true", "1"}


def test_lerobot_executor_builds_current_so_follower_config(monkeypatch, tmp_path: Path):
    captured: dict[str, object] = {}

    def _fake_make_robot_from_config(config):
        captured["config"] = config
        return type("FakeRobot", (), {"is_connected": False})()

    monkeypatch.setattr("lerobot.robots.utils.make_robot_from_config", _fake_make_robot_from_config)
    executor = LeRobotSOARMExecutor(
        enable_robot=True,
        connect_robot=False,
        robot_port="/dev/cu.fake",
        robot_id="robot-test",
        calibration_dir=tmp_path / "robot_calibration",
    )
    executor._build_robot()
    config = captured["config"]
    assert config.__class__.__name__ == "SOFollowerRobotConfig"
    assert config.port == "/dev/cu.fake"
    assert config.id == "robot-test"
    assert str(config.calibration_dir).endswith("robot_calibration")
    assert config.type in {"so101_follower", "so100_follower"}


def test_calibrate_on_connect_is_passed_to_executor(monkeypatch):
    calls: list[bool] = []

    class _FakeRobot:
        is_connected = False
        calibration = {}

        def connect(self, calibrate: bool = True):
            calls.append(calibrate)
            self.is_connected = True

    monkeypatch.setattr(
        "lerobot.research.robot_runtime.LeRobotSOARMExecutor._build_robot",
        lambda self: _FakeRobot(),
    )
    LeRobotSOARMExecutor(
        enable_robot=True,
        connect_robot=True,
        robot_port="/dev/cu.fake",
        calibrate_on_connect=True,
    )
    assert calls == [True]


def test_collect_robot_calibration_info_reports_expected_default_path(tmp_path: Path):
    args = Namespace(
        robot_id="so101_follower",
        robot_type="so101_follower",
        robot_calibration_dir="",
        calibrate_on_connect="false",
    )
    info = _collect_robot_calibration_info(args)
    assert info["robot_id"] == "so101_follower"
    assert any(path.endswith("/robots/so_follower/so101_follower.json") for path in info["expected_calibration_paths"])


def test_run_robot_connection_check_includes_calibration_info_for_dryrun(tmp_path: Path):
    args = Namespace(
        robot_backend="dryrun",
        enable_robot=False,
        robot_port=None,
        robot_id="so101_follower",
        robot_type="so101_follower",
        robot_calibration_dir="",
        calibrate_on_connect="false",
        print_calibration_info="true",
        speed="low",
    )
    payload = json.loads(run_robot_connection_check(args))
    assert "expected_calibration_paths" in payload
    assert payload["robot_id"] == "so101_follower"


def test_run_robot_vlm_demo_records_camera_index_and_role(tmp_path: Path):
    csv_path = run_robot_vlm_demo(_robot_demo_args(tmp_path, forced_route="A", camera_index=1, camera_role="overhead"))
    row = next(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    assert row["camera_index"] == "1"
    assert row["camera_role"] == "overhead"


def test_run_robot_motion_calibration_saves_comparison_artifacts(tmp_path: Path):
    args = Namespace(
        robot_backend="dryrun",
        camera_backend="dummy",
        camera_index=1,
        camera_role="overhead",
        camera_config=str(tmp_path / "camera_config.json"),
        enable_robot=False,
        robot_port=None,
        robot_id="so101_route_demo",
        robot_type="so101_follower",
        robot_calibration_dir="",
        calibrate_on_connect="false",
        print_calibration_info="false",
        speed="low",
        actions=["forward"],
        repeat_counts=[1],
        out=str(tmp_path / "robot_motion_calibration.csv"),
    )
    csv_path = run_robot_motion_calibration(args)
    row = next(csv.DictReader(Path(csv_path).open("r", encoding="utf-8")))
    assert Path(row["before_image_path"]).is_file()
    assert Path(row["after_image_path"]).is_file()
    assert Path(row["side_by_side_image_path"]).is_file()
    assert Path(row["diff_image_path"]).is_file()


def test_vlm_route_prompt_mentions_symbol_legend_and_json_only_output():
    prompt = build_vlm_route_system_prompt()
    assert "red X / ❌ = previous failure" in prompt
    assert "green check / ✅ = previous success or useful route" in prompt
    assert "yellow warning / ⚠ = risky route" in prompt
    assert "circular arrow / ↺ = loop or repeated-action failure" in prompt
    assert "hourglass / ⏳ = timeout" in prompt
    assert '{"route_id":"B"}' in prompt
    assert "Do not output explanations, coordinates, joint angles, speed, trajectory, or motor values." in prompt


def test_vlm_route_prompt_updates_for_visual_and_text_memory():
    visual_prompt = build_vlm_route_system_prompt(memory_presentation="visual", memory_marker_type="uncertainty")
    assert "M marks the remembered location of the target object from a previous observation." in visual_prompt
    assert "The translucent region around M indicates uncertainty about the remembered target location." in visual_prompt
    text_prompt = build_vlm_route_system_prompt(memory_presentation="text")
    assert "Use the text memory to infer where the target object was last seen." in text_prompt


def test_extract_target_object_supports_japanese_and_english():
    assert extract_target_object("ペンを掴め") == "pen"
    assert extract_target_object("penを掴め") == "pen"
    assert extract_target_object("ボトルを掴め") == "bottle"
    assert extract_target_object("コップを掴め") == "cup"
    assert extract_target_object("箱をどかして") == "box"
    assert extract_target_object("布をどかして") == "cloth"


def test_object_memory_record_can_be_saved_and_loaded(tmp_path: Path):
    memory_path = tmp_path / "object_memory.jsonl"
    append_object_memory(
        memory_path,
        ObjectMemoryRecord(
            memory_id="mem_001",
            object_name="pen",
            last_seen_x=120,
            last_seen_y=220,
            last_seen_norm_x=0.2,
            last_seen_norm_y=0.4,
            occluder_type="cloth",
        ),
    )
    records = load_object_memory(memory_path)
    assert len(records) == 1
    assert records[0].object_name == "pen"


def test_object_memory_latest_lookup_returns_latest_pen(tmp_path: Path):
    memory_path = tmp_path / "object_memory.jsonl"
    append_object_memory(memory_path, ObjectMemoryRecord(memory_id="mem_001", object_name="pen", last_seen_norm_x=0.2, last_seen_norm_y=0.3))
    append_object_memory(memory_path, ObjectMemoryRecord(memory_id="mem_002", object_name="pen", last_seen_norm_x=0.4, last_seen_norm_y=0.5))
    latest = find_latest_object_memory(load_object_memory(memory_path), object_name="pen")
    assert latest is not None
    assert latest.memory_id == "mem_002"


def test_visible_scene_updates_object_memory_and_logs_target(tmp_path: Path):
    visible_image = tmp_path / "pen_visible.png"
    _make_scene(visible_image, occluded=False)
    memory_path = tmp_path / "object_memory.jsonl"
    csv_path = run_robot_vlm_demo(
        _robot_demo_args(
            tmp_path,
            observation_source="image_file",
            input_image=str(visible_image),
            forced_route="B",
            task_instruction="ペンを掴め",
            target_norm_x=0.44,
            target_norm_y=0.60,
            update_object_memory="true",
            object_memory_path=str(memory_path),
        )
    )
    row = next(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    assert row["target_object"] == "pen"
    assert row["target_source"] == "visible_target"
    assert row["target_visible"] in {"True", "true", "1"}
    memories = load_object_memory(memory_path)
    assert memories and memories[-1].object_name == "pen"


def test_text_memory_uses_prompt_memory_without_visual_marker(tmp_path: Path):
    visible_image = tmp_path / "pen_visible.png"
    occluded_image = tmp_path / "pen_occluded.png"
    _make_scene(visible_image, occluded=False)
    _make_scene(occluded_image, occluded=True)
    memory_path = tmp_path / "object_memory.jsonl"
    append_object_memory(
        memory_path,
        ObjectMemoryRecord(
            memory_id="mem_pen",
            object_name="pen",
            last_seen_norm_x=0.44,
            last_seen_norm_y=0.60,
            confidence=0.9,
            source_image=str(visible_image),
        ),
    )
    csv_path = run_robot_vlm_demo(
        _robot_demo_args(
            tmp_path,
            observation_source="image_file",
            input_image=str(occluded_image),
            forced_route="B",
            use_object_memory="true",
            object_memory_path=str(memory_path),
            memory_presentation="text",
            out_dir=tmp_path / "out_text",
        )
    )
    row = next(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    assert row["memory_presentation"] == "text"
    assert row["object_memory_used"] in {"True", "true", "1"}
    assert "last seen" in row["memory_text"]
    assert "memory_marker_" not in row["annotation_types"]


def test_visual_memory_point_uncertainty_and_occlusion_modes_log_expected_fields(tmp_path: Path):
    occluded_image = tmp_path / "pen_occluded.png"
    _make_scene(occluded_image, occluded=True)
    memory_path = tmp_path / "object_memory.jsonl"
    append_object_memory(
        memory_path,
        ObjectMemoryRecord(
            memory_id="mem_pen",
            object_name="pen",
            last_seen_norm_x=0.44,
            last_seen_norm_y=0.60,
            confidence=0.45,
            occluder_type="cloth",
        ),
    )
    for marker_type in ("point", "uncertainty", "occlusion"):
        csv_path = run_robot_vlm_demo(
            _robot_demo_args(
                tmp_path,
                observation_source="image_file",
                input_image=str(occluded_image),
                forced_route="B",
                use_object_memory="true",
                object_memory_path=str(memory_path),
                memory_presentation="visual",
                memory_marker_type=marker_type,
                out_dir=tmp_path / f"out_{marker_type}",
            )
        )
        row = next(csv.DictReader(csv_path.open("r", encoding="utf-8")))
        assert row["memory_presentation"] == "visual"
        assert row["memory_marker_type"] == marker_type
        assert row["object_memory_used"] in {"True", "true", "1"}
        assert row["target_source"] == "object_memory"
        assert f"memory_marker_{marker_type}" in row["annotation_types"]
        assert Path(row["annotated_image_path"]).is_file()


def test_visual_occlusion_annotation_looks_distinct_from_point_and_uncertainty(tmp_path: Path):
    occluded_image = tmp_path / "pen_occluded.png"
    _make_scene(occluded_image, occluded=True)
    memory_path = tmp_path / "object_memory.jsonl"
    append_object_memory(
        memory_path,
        ObjectMemoryRecord(
            memory_id="mem_pen",
            object_name="pen",
            last_seen_norm_x=0.44,
            last_seen_norm_y=0.60,
            confidence=0.45,
            occluder_type="box",
        ),
    )
    image_arrays: dict[str, np.ndarray] = {}
    for marker_type in ("point", "uncertainty", "occlusion"):
        csv_path = run_robot_vlm_demo(
            _robot_demo_args(
                tmp_path,
                observation_source="image_file",
                input_image=str(occluded_image),
                forced_route="B",
                use_object_memory="true",
                object_memory_path=str(memory_path),
                memory_presentation="visual",
                memory_marker_type=marker_type,
                out_dir=tmp_path / f"annot_{marker_type}",
            )
        )
        row = next(csv.DictReader(csv_path.open("r", encoding="utf-8")))
        image_arrays[marker_type] = np.array(Image.open(row["annotated_image_path"]).convert("RGB"))
    point_vs_occlusion = np.abs(image_arrays["point"].astype(int) - image_arrays["occlusion"].astype(int)).sum()
    uncertainty_vs_occlusion = np.abs(image_arrays["uncertainty"].astype(int) - image_arrays["occlusion"].astype(int)).sum()
    occlusion = image_arrays["occlusion"]
    red_dominant_pixels = np.count_nonzero((occlusion[:, :, 0] > 150) & (occlusion[:, :, 0] > occlusion[:, :, 1] + 25))
    assert point_vs_occlusion > 0
    assert uncertainty_vs_occlusion > 0
    assert red_dominant_pixels > 500


def test_route_candidates_follow_route_start_and_memory_target():
    candidates = build_macro_route_candidates_for_goal(
        start_norm=(0.50, 0.88),
        goal_norm=(0.44, 0.60),
        image_size=(640, 480),
    )
    assert len(candidates) == 3
    assert all(candidate.cells[0] == (320, 422) for candidate in candidates)
    assert all(candidate.cells[-1] == (281, 288) for candidate in candidates)


def test_csv_contains_object_memory_and_route_start_fields(tmp_path: Path):
    input_image = tmp_path / "scene.png"
    _make_scene(input_image, occluded=False)
    csv_path = run_robot_vlm_demo(
        _robot_demo_args(
            tmp_path,
            observation_source="image_file",
            input_image=str(input_image),
            forced_route="B",
            target_norm_x=0.44,
            target_norm_y=0.60,
            memory_presentation="visual",
            memory_marker_type="point",
        )
    )
    row = next(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    for field_name in (
        "task_instruction",
        "target_object",
        "target_x",
        "target_y",
        "target_norm_x",
        "target_norm_y",
        "target_source",
        "target_visible",
        "visibility_state",
        "occluder_type",
        "object_memory_path",
        "object_memory_used",
        "object_memory_id",
        "object_memory_confidence",
        "memory_presentation",
        "memory_marker_type",
        "memory_text",
        "route_start_x",
        "route_start_y",
        "route_start_norm_x",
        "route_start_norm_y",
    ):
        assert field_name in row
