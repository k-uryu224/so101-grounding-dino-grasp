from __future__ import annotations

import argparse
import base64
import json
import logging
import multiprocessing as mp
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2  # type: ignore

from lerobot.cameras import ColorMode, make_cameras_from_configs
from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot.cameras.zmq import ZMQCameraConfig
from lerobot.datasets import LeRobotDataset, aggregate_pipeline_dataset_features, create_initial_features
from lerobot.processor import make_default_processors
from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from lerobot.robots.utils import make_robot_from_config
from lerobot.scripts.lerobot_record import record_loop
from lerobot.teleoperators.so_leader.config_so_leader import SOLeaderTeleopConfig
from lerobot.teleoperators.utils import make_teleoperator_from_config
from lerobot.utils.feature_utils import combine_feature_dicts
from lerobot.utils.import_utils import _zmq_available, require_package

if _zmq_available:
    import zmq
else:
    zmq = None

LOGGER = logging.getLogger(__name__)

DEFAULT_TASK = "pick up the sponge block"
DEFAULT_OUTPUT_DIR = Path("results/so101_lab/vla_grasp_dataset")
DEFAULT_SCHEMA_REPORT_JSON = DEFAULT_OUTPUT_DIR / "schema_check_report.json"
DEFAULT_SCHEMA_REPORT_MD = DEFAULT_OUTPUT_DIR / "schema_check_report.md"
DEFAULT_IMAGE_ONLY_REPORT_JSON = DEFAULT_OUTPUT_DIR / "image_only_check_report.json"
DEFAULT_IMAGE_ONLY_REPORT_MD = DEFAULT_OUTPUT_DIR / "image_only_check_report.md"
DEFAULT_IMAGE_ONLY_OUTPUT_DIR = DEFAULT_OUTPUT_DIR / "image_only_captures"
DEFAULT_LOCAL_ZMQ_STATUS_DIR = DEFAULT_OUTPUT_DIR / "mixed_zmq_recording_worker_status"
EXPECTED_CAMERA_ORDER = ("side", "wrist", "overhead")
CAMERA_CONNECT_ORDER = ("wrist", "side", "overhead")
LOCAL_ZMQ_WORKER_READY_TIMEOUT_S = 20.0
SMOLVLA_IMAGE_RENAME_MAP = {
    "observation.images.overhead": "observation.images.camera1",
    "observation.images.side": "observation.images.camera2",
    "observation.images.wrist": "observation.images.camera3",
}


@dataclass
class SO101SmolVLARecordingConfig:
    config_name: str
    task: str
    dataset_root: str
    dataset_repo_id: str
    fps: int
    max_episodes: int
    episode_time_s: int
    use_videos: bool
    dry_run: bool
    schema_check_only: bool
    manual_episode_start: bool
    robot: dict[str, Any]
    teleop: dict[str, Any] | None
    notes: list[str]


@dataclass(frozen=True)
class LocalZMQWorkerSpec:
    role: str
    index: int
    port: int
    server_address: str
    camera_name: str
    capture_width: int
    capture_height: int
    capture_fps: int
    publish_fps: int
    warmup_s: float


@dataclass
class LocalZMQWorkerStatus:
    role: str
    index: int
    port: int
    capture_width: int
    capture_height: int
    capture_fps: int
    publish_fps: int
    warmup_s: float
    opened: bool = False
    server_ready: bool = False
    startup_failed: bool = False
    startup_stage: str = "init"
    frames_ok: int = 0
    frames_failed: int = 0
    first_frame_delay_s: float | None = None
    actual_width: int | None = None
    actual_height: int | None = None
    actual_fps: float | None = None
    last_image_path: str | None = None
    last_error: str | None = None


def str_to_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def _status_path(status_dir: Path, role: str) -> Path:
    return status_dir / f"{role}_status.json"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _save_image(frame: Any, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), frame):
        raise RuntimeError(f"failed to write image to {path}")
    return str(path)


def _encode_bgr_frame(frame: Any) -> str:
    ok, buffer = cv2.imencode(".jpg", frame)
    if not ok:
        raise RuntimeError("failed to encode frame as jpeg")
    return base64.b64encode(buffer).decode("utf-8")


def _get_camera_mode(robot_payload: dict[str, Any]) -> str:
    explicit_mode = str(robot_payload.get("camera_mode", "")).strip().lower()
    if explicit_mode:
        return explicit_mode

    camera_payloads = dict(robot_payload.get("cameras", {}))
    if not camera_payloads:
        return "opencv"
    camera_types = {str(payload.get("type", "opencv")) for payload in camera_payloads.values()}
    if camera_types == {"opencv"}:
        return "opencv"
    if camera_types == {"zmq"}:
        return "mixed_zmq"
    raise ValueError(f"Unable to infer camera mode from camera types: {sorted(camera_types)}")


def _make_camera_config(camera_payload: dict[str, Any]) -> Any:
    camera_type = str(camera_payload.get("type", "opencv"))
    if camera_type == "opencv":
        return OpenCVCameraConfig(
            index_or_path=camera_payload["index_or_path"],
            width=int(camera_payload["width"]),
            height=int(camera_payload["height"]),
            fps=int(camera_payload["fps"]),
            warmup_s=float(camera_payload.get("warmup_s", 1.0)),
        )
    if camera_type == "zmq":
        return ZMQCameraConfig(
            server_address=str(camera_payload["server_address"]),
            port=int(camera_payload["port"]),
            camera_name=str(camera_payload.get("camera_name", camera_payload.get("role", "zmq_camera"))),
            width=int(camera_payload["width"]),
            height=int(camera_payload["height"]),
            fps=int(camera_payload["fps"]),
            timeout_ms=int(camera_payload.get("timeout_ms", 5000)),
            warmup_s=max(1, int(float(camera_payload.get("warmup_s", 1.0)))),
            color_mode=ColorMode.BGR,
        )
    raise ValueError(f"Unsupported camera type for v0 dataset recorder: {camera_type!r}.")


def _build_local_zmq_worker_spec(role: str, camera_payload: dict[str, Any]) -> LocalZMQWorkerSpec:
    local_capture = dict(camera_payload.get("local_capture", {}))
    if "index_or_path" not in local_capture:
        raise ValueError(f"Local mixed_zmq camera '{role}' is missing local_capture.index_or_path")
    return LocalZMQWorkerSpec(
        role=role,
        index=int(local_capture["index_or_path"]),
        port=int(camera_payload["port"]),
        server_address=str(camera_payload.get("server_address", "127.0.0.1")),
        camera_name=str(camera_payload.get("camera_name", role)),
        capture_width=int(local_capture.get("width", camera_payload["width"])),
        capture_height=int(local_capture.get("height", camera_payload["height"])),
        capture_fps=int(local_capture.get("capture_fps", 30)),
        publish_fps=int(local_capture.get("publish_fps", camera_payload["fps"])),
        warmup_s=float(local_capture.get("warmup_s", camera_payload.get("warmup_s", 1.0))),
    )


def _make_local_zmq_worker_status(spec: LocalZMQWorkerSpec) -> LocalZMQWorkerStatus:
    return LocalZMQWorkerStatus(
        role=spec.role,
        index=spec.index,
        port=spec.port,
        capture_width=spec.capture_width,
        capture_height=spec.capture_height,
        capture_fps=spec.capture_fps,
        publish_fps=spec.publish_fps,
        warmup_s=spec.warmup_s,
    )


def _update_local_zmq_worker_status(status_dir: Path, status: LocalZMQWorkerStatus) -> None:
    _write_json(_status_path(status_dir, status.role), asdict(status))


def _validate_camera_layout(robot_payload: dict[str, Any]) -> None:
    cameras = dict(robot_payload.get("cameras", {}))
    missing_cameras = [name for name in EXPECTED_CAMERA_ORDER if name not in cameras]
    unexpected_cameras = [name for name in cameras if name not in EXPECTED_CAMERA_ORDER]
    if missing_cameras or unexpected_cameras:
        raise ValueError(
            "SO101 SmolVLA grasp dataset recorder expects exactly the side/wrist/overhead camera set. "
            f"missing={missing_cameras}, unexpected={unexpected_cameras}"
        )

    camera_mode = _get_camera_mode(robot_payload)
    if camera_mode == "opencv":
        used_indices = {int(camera_payload["index_or_path"]) for camera_payload in cameras.values()}
        if used_indices != {0, 1, 2}:
            raise ValueError(
                "SO101 SmolVLA grasp dataset recorder expects camera indices {0, 1, 2}. "
                f"Got {sorted(used_indices)} instead."
            )
        return

    if camera_mode != "mixed_zmq":
        raise ValueError(f"Unsupported camera_mode for SO101 SmolVLA grasp dataset recorder: {camera_mode!r}")

    expected_sources = {"side": "local_zmq", "wrist": "local_zmq", "overhead": "remote_zmq"}
    local_indices: set[int] = set()
    for camera_key in EXPECTED_CAMERA_ORDER:
        camera_payload = cameras[camera_key]
        camera_type = str(camera_payload.get("type", ""))
        source = str(camera_payload.get("source", ""))
        if camera_type != "zmq":
            raise ValueError(f"mixed_zmq mode requires type='zmq' for camera '{camera_key}', got {camera_type!r}")
        if source != expected_sources[camera_key]:
            raise ValueError(
                f"mixed_zmq mode requires source={expected_sources[camera_key]!r} for camera '{camera_key}', "
                f"got {source!r}"
            )
        if source == "local_zmq":
            worker_spec = _build_local_zmq_worker_spec(camera_key, camera_payload)
            if worker_spec.index == 3:
                raise ValueError("camera index 3 is reserved for the Mac built-in camera and must not be opened.")
            if worker_spec.server_address not in {"127.0.0.1", "localhost"}:
                raise ValueError(
                    f"local_zmq camera '{camera_key}' must publish from loopback, got {worker_spec.server_address!r}"
                )
            local_indices.add(worker_spec.index)
        elif int(camera_payload["port"]) <= 0:
            raise ValueError(f"remote_zmq camera '{camera_key}' must have a positive port.")

    if local_indices != {0, 1}:
        raise ValueError(
            "mixed_zmq mode expects local USB indices {0, 1} for side and wrist, never index 3. "
            f"Got {sorted(local_indices)} instead."
        )


def _build_robot_config(payload: dict[str, Any]) -> Any:
    robot_type = str(payload.get("type", "so101_follower"))
    if robot_type == "so101_follower":
        _validate_camera_layout(payload)
        camera_payloads = dict(payload.get("cameras", {}))
        cameras = {
            key: _make_camera_config(camera_payloads[key])
            for key in CAMERA_CONNECT_ORDER
        }
        return SOFollowerRobotConfig(
            port=str(payload.get("port", "")),
            id=str(payload.get("id", "so101_follower")),
            cameras=cameras,
            skip_motor_check=bool(payload.get("skip_motor_check", True)),
            disable_torque_on_disconnect=bool(payload.get("disable_torque_on_disconnect", True)),
            use_degrees=bool(payload.get("use_degrees", True)),
            max_relative_target=payload.get("max_relative_target"),
        )
    if robot_type == "mock_robot":
        from tests.mocks.mock_robot import MockRobotConfig

        return MockRobotConfig(
            n_motors=int(payload.get("n_motors", 6)),
            random_values=bool(payload.get("random_values", False)),
            static_values=payload.get("static_values"),
            calibrated=bool(payload.get("calibrated", True)),
        )
    raise ValueError(f"Unsupported robot.type for v0 dataset recorder: {robot_type!r}")


def _build_teleop_config(payload: dict[str, Any] | None) -> Any | None:
    if payload is None:
        return None
    teleop_type = str(payload.get("type", "so101_leader"))
    if teleop_type == "so101_leader":
        return SOLeaderTeleopConfig(
            port=str(payload.get("port", "")),
            id=str(payload.get("id", "so101_leader")),
            use_degrees=bool(payload.get("use_degrees", True)),
        )
    if teleop_type == "mock_teleop":
        from tests.mocks.mock_teleop import MockTeleopConfig

        return MockTeleopConfig(
            n_motors=int(payload.get("n_motors", 6)),
            random_values=bool(payload.get("random_values", False)),
            static_values=payload.get("static_values"),
            calibrated=bool(payload.get("calibrated", True)),
        )
    raise ValueError(f"Unsupported teleop.type for v0 dataset recorder: {teleop_type!r}")


def load_recording_config(config_path: str | Path) -> SO101SmolVLARecordingConfig:
    payload = json.loads(Path(config_path).read_text(encoding="utf-8"))
    return SO101SmolVLARecordingConfig(
        config_name=str(payload.get("config_name", "record_sponge_block_v0")),
        task=str(payload.get("task", DEFAULT_TASK)),
        dataset_root=str(payload.get("dataset_root", "results/lerobot_datasets/so101-sponge-block-smolvla-grasp-v1")),
        dataset_repo_id=str(payload.get("dataset_repo_id", "k-uryu/so101-sponge-block-smolvla-grasp-v1")),
        fps=int(payload.get("fps", 30)),
        max_episodes=int(payload.get("max_episodes", 5)),
        episode_time_s=int(payload.get("episode_time_s", 10)),
        use_videos=bool(payload.get("use_videos", True)),
        dry_run=bool(payload.get("dry_run", True)),
        schema_check_only=bool(payload.get("schema_check_only", True)),
        manual_episode_start=bool(payload.get("manual_episode_start", False)),
        robot=dict(payload.get("robot", {})),
        teleop=dict(payload["teleop"]) if payload.get("teleop") is not None else None,
        notes=list(payload.get("notes", [])),
    )


def apply_cli_overrides(
    config: SO101SmolVLARecordingConfig,
    *,
    task: str | None,
    dataset_root: str | None,
    dataset_repo_id: str | None,
    max_episodes: int | None,
    episode_time_s: int | None,
    dry_run: bool | None,
    schema_check_only: bool | None,
    manual_episode_start: bool | None,
) -> SO101SmolVLARecordingConfig:
    return SO101SmolVLARecordingConfig(
        config_name=config.config_name,
        task=task or config.task,
        dataset_root=dataset_root or config.dataset_root,
        dataset_repo_id=dataset_repo_id or config.dataset_repo_id,
        fps=config.fps,
        max_episodes=max_episodes if max_episodes is not None else config.max_episodes,
        episode_time_s=episode_time_s if episode_time_s is not None else config.episode_time_s,
        use_videos=config.use_videos,
        dry_run=config.dry_run if dry_run is None else dry_run,
        schema_check_only=config.schema_check_only if schema_check_only is None else schema_check_only,
        manual_episode_start=(
            config.manual_episode_start if manual_episode_start is None else manual_episode_start
        ),
        robot=config.robot,
        teleop=config.teleop,
        notes=config.notes,
    )


def instantiate_runtime_objects(config: SO101SmolVLARecordingConfig) -> tuple[Any, Any | None]:
    robot = make_robot_from_config(_build_robot_config(config.robot))
    teleop_cfg = _build_teleop_config(config.teleop)
    teleop = make_teleoperator_from_config(teleop_cfg) if teleop_cfg is not None else None
    return robot, teleop


def prompt_manual_episode_start(episode_index: int, total_episodes: int) -> None:
    human_episode_index = episode_index + 1
    print()
    print(f"=== Episode {human_episode_index}/{total_episodes} ===")
    print("Reset the scene:")
    print("  - Put the sponge block back to the start position.")
    print("  - Move the robot arm to the start pose.")
    print("  - Open the gripper.")
    input(f"Press ENTER to start recording episode {human_episode_index}.")


def run_episode_countdown(episode_index: int, total_episodes: int, episode_time_s: int | float) -> None:
    human_episode_index = episode_index + 1
    for remaining_s in (3, 2, 1):
        print(f"Starting in {remaining_s}...")
        time.sleep(1.0)
    print(f"Recording episode {human_episode_index}/{total_episodes} for {float(episode_time_s):.1f} seconds...")


def announce_episode_finished(episode_index: int, total_episodes: int) -> None:
    human_episode_index = episode_index + 1
    print(f"Finished episode {human_episode_index}/{total_episodes}.")
    print("Keep the grasped/lifted pose only until recording stops.")
    print("Now reset the scene for the next episode.")


def safe_disconnect_device(device: Any, *, label: str) -> None:
    if device is None or not getattr(device, "is_connected", False):
        return
    try:
        device.disconnect()
    except Exception as exc:
        LOGGER.warning("Ignoring %s disconnect error during shutdown: %s", label, exc)


def _open_capture_lenient(spec: LocalZMQWorkerSpec) -> tuple[Any, dict[str, Any]]:
    capture = cv2.VideoCapture(spec.index)
    if not capture.isOpened():
        raise RuntimeError(f"failed to open camera index={spec.index}")

    capture.set(cv2.CAP_PROP_FRAME_WIDTH, float(spec.capture_width))
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, float(spec.capture_height))
    capture.set(cv2.CAP_PROP_FPS, float(spec.capture_fps))

    actuals = {
        "actual_width": int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH))),
        "actual_height": int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))),
        "actual_fps": float(capture.get(cv2.CAP_PROP_FPS)),
    }
    return capture, actuals


def _local_zmq_worker_process(spec: LocalZMQWorkerSpec, status_dir: str, output_root: str, stop_flag: Any) -> None:
    require_package("pyzmq", extra="pyzmq-dep", import_name="zmq")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    status_dir_path = Path(status_dir)
    output_root_path = Path(output_root)
    status = _make_local_zmq_worker_status(spec)
    _update_local_zmq_worker_status(status_dir_path, status)

    context: Any = None
    socket: Any = None
    capture: Any = None
    start_time = time.perf_counter()
    last_publish_ts = 0.0
    publish_period_s = 1.0 / max(1, spec.publish_fps)

    try:
        status.startup_stage = "open_capture"
        _update_local_zmq_worker_status(status_dir_path, status)
        capture, actuals = _open_capture_lenient(spec)
        status.opened = True
        status.actual_width = actuals["actual_width"]
        status.actual_height = actuals["actual_height"]
        status.actual_fps = actuals["actual_fps"]

        status.startup_stage = "bind_zmq"
        _update_local_zmq_worker_status(status_dir_path, status)
        context = zmq.Context()
        socket = context.socket(zmq.PUB)
        socket.setsockopt(zmq.SNDHWM, 20)
        socket.setsockopt(zmq.LINGER, 0)
        socket.bind(f"tcp://{spec.server_address}:{spec.port}")

        status.server_ready = True
        status.startup_stage = "streaming"
        _update_local_zmq_worker_status(status_dir_path, status)

        while not stop_flag.is_set():
            ok, frame = capture.read()
            if not ok or frame is None:
                status.frames_failed += 1
                status.last_error = "capture.read returned no frame"
                _update_local_zmq_worker_status(status_dir_path, status)
                time.sleep(0.02)
                continue

            now_perf = time.perf_counter()
            if status.first_frame_delay_s is None:
                status.first_frame_delay_s = now_perf - start_time

            if now_perf - last_publish_ts < publish_period_s:
                continue

            try:
                message = {
                    "timestamps": {spec.camera_name: time.time()},
                    "images": {spec.camera_name: _encode_bgr_frame(frame)},
                }
                socket.send_string(json.dumps(message), flags=zmq.NOBLOCK)
                status.frames_ok += 1
                status.last_image_path = _save_image(
                    frame, output_root_path / f"mixed_recording_local_worker_{spec.role}_latest.jpg"
                )
                last_publish_ts = now_perf
                _update_local_zmq_worker_status(status_dir_path, status)
            except zmq.Again:
                status.frames_failed += 1
                status.last_error = "zmq send would block"
                _update_local_zmq_worker_status(status_dir_path, status)
            except Exception as exc:
                status.frames_failed += 1
                status.last_error = str(exc)
                _update_local_zmq_worker_status(status_dir_path, status)
                time.sleep(0.05)
    except Exception as exc:
        status.startup_failed = True
        status.server_ready = False
        status.last_error = str(exc)
        _update_local_zmq_worker_status(status_dir_path, status)
    finally:
        if capture is not None:
            capture.release()
        if socket is not None:
            socket.close()
        if context is not None:
            context.term()
        _update_local_zmq_worker_status(status_dir_path, status)


def _load_local_zmq_worker_statuses(status_dir: Path, roles: list[str]) -> dict[str, dict[str, Any]]:
    statuses: dict[str, dict[str, Any]] = {}
    for role in roles:
        path = _status_path(status_dir, role)
        if path.exists():
            statuses[role] = json.loads(path.read_text(encoding="utf-8"))
    return statuses


def _wait_for_local_zmq_worker_states(
    status_dir: Path,
    roles: list[str],
    timeout_s: float,
) -> dict[str, dict[str, Any]]:
    deadline = time.perf_counter() + timeout_s
    latest: dict[str, dict[str, Any]] = {}
    while time.perf_counter() < deadline:
        latest = _load_local_zmq_worker_statuses(status_dir, roles)
        if len(latest) == len(roles):
            if all(status.get("server_ready") or status.get("startup_failed") for status in latest.values()):
                return latest
        time.sleep(0.1)
    return latest


def _get_local_zmq_worker_specs(robot_payload: dict[str, Any]) -> list[LocalZMQWorkerSpec]:
    if _get_camera_mode(robot_payload) != "mixed_zmq":
        return []

    camera_payloads = dict(robot_payload.get("cameras", {}))
    specs: list[LocalZMQWorkerSpec] = []
    for role in CAMERA_CONNECT_ORDER:
        camera_payload = camera_payloads[role]
        if str(camera_payload.get("source", "")) == "local_zmq":
            specs.append(_build_local_zmq_worker_spec(role, camera_payload))
    return specs


@contextmanager
def managed_local_zmq_workers(
    config: SO101SmolVLARecordingConfig,
    *,
    status_dir: Path = DEFAULT_LOCAL_ZMQ_STATUS_DIR,
    output_root: Path = DEFAULT_OUTPUT_DIR,
):
    worker_specs = _get_local_zmq_worker_specs(config.robot)
    if not worker_specs:
        yield {}
        return

    require_package("pyzmq", extra="pyzmq-dep", import_name="zmq")
    status_dir.mkdir(parents=True, exist_ok=True)
    for spec in worker_specs:
        path = _status_path(status_dir, spec.role)
        if path.exists():
            path.unlink()

    ctx = mp.get_context("spawn")
    stop_flag = ctx.Event()
    workers: list[mp.Process] = []
    try:
        for spec in worker_specs:
            process = ctx.Process(
                target=_local_zmq_worker_process,
                args=(spec, str(status_dir), str(output_root), stop_flag),
                name=f"mixed_recording_worker_{spec.role}",
            )
            process.start()
            workers.append(process)

        worker_statuses = _wait_for_local_zmq_worker_states(
            status_dir=status_dir,
            roles=[spec.role for spec in worker_specs],
            timeout_s=LOCAL_ZMQ_WORKER_READY_TIMEOUT_S,
        )
        startup_failures = {
            role: status
            for role, status in worker_statuses.items()
            if status.get("startup_failed") or not status.get("server_ready")
        }
        if len(worker_statuses) != len(worker_specs) or startup_failures:
            raise RuntimeError(
                "Failed to start local mixed_zmq camera workers. "
                f"statuses={json.dumps(worker_statuses, ensure_ascii=False)}"
            )
        yield worker_statuses
    finally:
        stop_flag.set()
        for process in workers:
            process.join(timeout=5.0)


def build_camera_config_summary_lines(config: SO101SmolVLARecordingConfig) -> list[str]:
    lines: list[str] = []
    camera_payloads = dict(config.robot.get("cameras", {}))
    if not camera_payloads:
        return lines
    camera_mode = _get_camera_mode(config.robot)
    for camera_key in CAMERA_CONNECT_ORDER:
        camera_cfg = camera_payloads[camera_key]
        if camera_mode == "opencv":
            lines.append(
                f"{camera_key} source=opencv index={int(camera_cfg['index_or_path'])} "
                f"fps={int(camera_cfg['fps'])} warmup_s={float(camera_cfg.get('warmup_s', 1.0))}"
            )
        else:
            source = str(camera_cfg.get("source", "remote_zmq"))
            base = (
                f"{camera_key} source={source} camera_name={str(camera_cfg.get('camera_name', camera_key))} "
                f"server_address={str(camera_cfg.get('server_address', '127.0.0.1'))} "
                f"port={int(camera_cfg['port'])} fps={int(camera_cfg['fps'])} "
                f"warmup_s={float(camera_cfg.get('warmup_s', 1.0))}"
            )
            if source == "local_zmq":
                worker_spec = _build_local_zmq_worker_spec(camera_key, camera_cfg)
                base += (
                    f" local_index={worker_spec.index} capture={worker_spec.capture_width}x{worker_spec.capture_height}"
                    f"@{worker_spec.capture_fps} publish_fps={worker_spec.publish_fps}"
                )
            lines.append(base)
    return lines


def build_dataset_features(robot: Any, *, use_videos: bool) -> dict[str, dict[str, Any]]:
    _teleop_action_processor, robot_action_processor, robot_observation_processor = make_default_processors()
    return combine_feature_dicts(
        aggregate_pipeline_dataset_features(
            pipeline=robot_action_processor,
            initial_features=create_initial_features(action=robot.action_features),
            use_videos=use_videos,
        ),
        aggregate_pipeline_dataset_features(
            pipeline=robot_observation_processor,
            initial_features=create_initial_features(observation=robot.observation_features),
            use_videos=use_videos,
        ),
    )


def build_schema_report(config: SO101SmolVLARecordingConfig, robot: Any, teleop: Any | None) -> dict[str, Any]:
    dataset_features = build_dataset_features(robot, use_videos=config.use_videos)
    camera_mode = _get_camera_mode(config.robot)
    camera_keys = sorted(key for key, value in robot.observation_features.items() if isinstance(value, tuple))
    camera_feature_shapes = {
        f"observation.images.{camera_key}": list(robot.observation_features[camera_key]) for camera_key in camera_keys
    }
    camera_configs = {}
    for camera_key in EXPECTED_CAMERA_ORDER:
        camera_cfg = config.robot["cameras"][camera_key]
        camera_entry = {
            "type": str(camera_cfg.get("type", camera_mode)),
            "width": int(camera_cfg["width"]),
            "height": int(camera_cfg["height"]),
            "fps": int(camera_cfg["fps"]),
            "warmup_s": float(camera_cfg.get("warmup_s", 1.0)),
            "feature_key": f"observation.images.{camera_key}",
            "feature_shape": camera_feature_shapes[f"observation.images.{camera_key}"],
        }
        if camera_mode == "opencv":
            camera_entry["index_or_path"] = int(camera_cfg["index_or_path"])
        else:
            camera_entry["source"] = str(camera_cfg.get("source", "remote_zmq"))
            camera_entry["server_address"] = str(camera_cfg["server_address"])
            camera_entry["port"] = int(camera_cfg["port"])
            camera_entry["camera_name"] = str(camera_cfg.get("camera_name", camera_key))
            if camera_entry["source"] == "local_zmq":
                worker_spec = _build_local_zmq_worker_spec(camera_key, camera_cfg)
                camera_entry["local_capture"] = {
                    "index_or_path": worker_spec.index,
                    "capture_width": worker_spec.capture_width,
                    "capture_height": worker_spec.capture_height,
                    "capture_fps": worker_spec.capture_fps,
                    "publish_fps": worker_spec.publish_fps,
                    "warmup_s": worker_spec.warmup_s,
                }
        camera_configs[camera_key] = camera_entry
    state_feature = dataset_features.get("observation.state", {})
    action_feature = dataset_features.get("action", {})
    required_frame_fields = [
        "observation.state",
        "observation.images.side",
        "observation.images.wrist",
        "observation.images.overhead",
        "action",
        "task",
    ]
    missing_required_fields = [field for field in required_frame_fields if field not in {*dataset_features.keys(), "task"}]
    expected_camera_fields = [f"observation.images.{camera_key}" for camera_key in EXPECTED_CAMERA_ORDER]
    missing_expected_camera_fields = [field for field in expected_camera_fields if field not in dataset_features]
    smolvla_compatibility = {
        "compatible": len(missing_required_fields) == 0 and len(missing_expected_camera_fields) == 0,
        "missing_required_fields": missing_required_fields,
        "expected_camera_fields": expected_camera_fields,
        "missing_expected_camera_fields": missing_expected_camera_fields,
        "rename_map_for_camera123": SMOLVLA_IMAGE_RENAME_MAP,
        "notes": [
            "Per-frame fields required for v0 are present in LeRobotDataset feature space."
            if not missing_required_fields and not missing_expected_camera_fields
            else "Required per-frame fields are incomplete.",
            "Camera keys stay semantic (`side`, `wrist`, `overhead`) during recording.",
            "Later SmolVLA checkpoint compatibility should use the provided rename_map for camera1/camera2/camera3.",
        ],
    }
    return {
        "config_name": config.config_name,
        "task": config.task,
        "dataset_root": config.dataset_root,
        "dataset_repo_id": config.dataset_repo_id,
        "fps": config.fps,
        "max_episodes": config.max_episodes,
        "episode_time_s": config.episode_time_s,
        "dry_run": config.dry_run,
        "schema_check_only": config.schema_check_only,
        "manual_episode_start": config.manual_episode_start,
        "robot_type": getattr(robot, "name", str(config.robot.get("type", ""))),
        "teleop_type": getattr(teleop, "name", None),
        "camera_mode": camera_mode,
        "camera_keys": camera_keys,
        "camera_count": len(camera_keys),
        "camera_connect_order": list(CAMERA_CONNECT_ORDER),
        "camera_configs": camera_configs,
        "camera_feature_shapes": camera_feature_shapes,
        "state_feature_names": list(state_feature.get("names", [])),
        "state_dim": int(state_feature.get("shape", (0,))[0]) if state_feature else 0,
        "action_feature_names": list(action_feature.get("names", [])),
        "action_dim": int(action_feature.get("shape", (0,))[0]) if action_feature else 0,
        "dataset_features": dataset_features,
        "required_frame_fields": required_frame_fields,
        "smolvla_finetuning_compatibility": smolvla_compatibility,
        "would_connect_to_robot_if_not_dry_run": not config.dry_run and not config.schema_check_only,
        "safety_note": "dry_run=true and schema_check_only=true do not connect to robot or teleop.",
    }


def render_schema_report_markdown(report: dict[str, Any]) -> str:
    compatibility = report["smolvla_finetuning_compatibility"]
    lines = [
        "# SO101 SmolVLA Dataset Schema Check",
        "",
        f"- task: `{report['task']}`",
        f"- dataset_root: `{report['dataset_root']}`",
        f"- dataset_repo_id: `{report['dataset_repo_id']}`",
        f"- fps: `{report['fps']}`",
        f"- camera_mode: `{report['camera_mode']}`",
        f"- state_dim: `{report['state_dim']}`",
        f"- action_dim: `{report['action_dim']}`",
        f"- camera_keys: `{report['camera_keys']}`",
        f"- camera_count: `{report['camera_count']}`",
        f"- camera_connect_order: `{report['camera_connect_order']}`",
        f"- dry_run: `{report['dry_run']}`",
        f"- schema_check_only: `{report['schema_check_only']}`",
        f"- manual_episode_start: `{report['manual_episode_start']}`",
        "",
        "## Camera Views",
        "",
    ]
    for camera_key in EXPECTED_CAMERA_ORDER:
        camera_cfg = report["camera_configs"][camera_key]
        line = (
            f"- `{camera_cfg['feature_key']}`: type=`{camera_cfg['type']}` "
            f"shape=`{camera_cfg['feature_shape']}` fps=`{camera_cfg['fps']}` "
            f"warmup_s=`{camera_cfg['warmup_s']}`"
        )
        if "index_or_path" in camera_cfg:
            line += f" index=`{camera_cfg['index_or_path']}`"
        else:
            line += (
                f" source=`{camera_cfg['source']}` server_address=`{camera_cfg['server_address']}` "
                f"port=`{camera_cfg['port']}` camera_name=`{camera_cfg['camera_name']}`"
            )
            if "local_capture" in camera_cfg:
                local_capture = camera_cfg["local_capture"]
                line += (
                    f" local_index=`{local_capture['index_or_path']}` "
                    f"capture=`{local_capture['capture_width']}x{local_capture['capture_height']}@"
                    f"{local_capture['capture_fps']}` publish_fps=`{local_capture['publish_fps']}`"
                )
        lines.append(line)
    lines.extend(
        [
            "",
            "## Required Frame Fields",
            "",
        ]
    )
    for field in report["required_frame_fields"]:
        lines.append(f"- `{field}`")
    lines.extend(
        [
            "",
            "## SmolVLA Camera Rename Map",
            "",
        ]
    )
    for source_key, target_key in report["smolvla_finetuning_compatibility"]["rename_map_for_camera123"].items():
        lines.append(f"- `{source_key}` -> `{target_key}`")
    lines.extend(
        [
            "",
            "## SmolVLA Compatibility",
            "",
            f"- compatible: `{compatibility['compatible']}`",
            f"- missing_required_fields: `{compatibility['missing_required_fields']}`",
            f"- missing_expected_camera_fields: `{compatibility['missing_expected_camera_fields']}`",
        ]
    )
    for note in compatibility["notes"]:
        lines.append(f"- {note}")
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- recording 時の camera key は `side` / `wrist` / `overhead` を維持する。",
            "- camera connect 順は `wrist` -> `side` -> `overhead` を使う。",
            "- mixed_zmq mode では main Mac は side/wrist を local worker 経由で ZMQ 取得し、overhead は remote ZMQ を読む。",
            "- Mac 内蔵カメラに当たる index `3` は使用しない。",
            "- 特定の SmolVLA checkpoint が `camera1/camera2/camera3` を要求する場合は、学習前または推論前に rename_map を適用する。",
            "- この schema check は実機接続を行わない。",
        ]
    )
    return "\n".join(lines) + "\n"


def write_schema_report(report: dict[str, Any], output_json: str | Path, output_md: str | Path) -> None:
    output_json = Path(output_json)
    output_md = Path(output_md)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    output_md.write_text(render_schema_report_markdown(report), encoding="utf-8")


def run_schema_check(
    config: SO101SmolVLARecordingConfig,
    *,
    output_json: str | Path = DEFAULT_SCHEMA_REPORT_JSON,
    output_md: str | Path = DEFAULT_SCHEMA_REPORT_MD,
) -> dict[str, Any]:
    LOGGER.info("Camera configuration summary before connect:")
    for line in build_camera_config_summary_lines(config):
        LOGGER.info("%s", line)
    robot, teleop = instantiate_runtime_objects(config)
    report = build_schema_report(config, robot, teleop)
    write_schema_report(report, output_json, output_md)
    LOGGER.info("Final dataset feature schema:\n%s", json.dumps(report["dataset_features"], ensure_ascii=False, indent=2))
    LOGGER.info(
        "camera_keys=%s state_dim=%s action_dim=%s fps=%s task=%s",
        report["camera_keys"],
        report["state_dim"],
        report["action_dim"],
        report["fps"],
        report["task"],
    )
    return report


def render_image_only_report_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# SO101 SmolVLA Mixed ZMQ Image-Only Check",
        "",
        f"- task: `{report['task']}`",
        f"- camera_mode: `{report['camera_mode']}`",
        f"- dry_run: `{report['dry_run']}`",
        f"- robot_connected: `{report['robot_connected']}`",
        "",
        "## Saved Images",
        "",
    ]
    for camera_key in EXPECTED_CAMERA_ORDER:
        camera_result = report["images"][camera_key]
        lines.append(
            f"- `observation.images.{camera_key}` -> `{camera_result['image_path']}` "
            f"shape=`{camera_result['shape']}` source=`{camera_result['source']}`"
        )
    lines.extend(["", "## Notes", ""])
    for note in report["notes"]:
        lines.append(f"- {note}")
    return "\n".join(lines) + "\n"


def write_image_only_report(report: dict[str, Any], output_json: str | Path, output_md: str | Path) -> None:
    output_json = Path(output_json)
    output_md = Path(output_md)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    output_md.write_text(render_image_only_report_markdown(report), encoding="utf-8")


def run_image_only_check(
    config: SO101SmolVLARecordingConfig,
    *,
    output_dir: str | Path = DEFAULT_IMAGE_ONLY_OUTPUT_DIR,
    output_json: str | Path = DEFAULT_IMAGE_ONLY_REPORT_JSON,
    output_md: str | Path = DEFAULT_IMAGE_ONLY_REPORT_MD,
) -> dict[str, Any]:
    LOGGER.info("Camera configuration summary before image-only connect:")
    for line in build_camera_config_summary_lines(config):
        LOGGER.info("%s", line)

    image_output_dir = Path(output_dir)
    image_output_dir.mkdir(parents=True, exist_ok=True)
    camera_configs = _build_robot_config(config.robot).cameras
    cameras = make_cameras_from_configs(camera_configs)
    report_images: dict[str, Any] = {}

    with managed_local_zmq_workers(config):
        try:
            for camera_key in CAMERA_CONNECT_ORDER:
                cameras[camera_key].connect()

            for camera_key in EXPECTED_CAMERA_ORDER:
                frame = cameras[camera_key].read()
                image_path = _save_image(frame, image_output_dir / f"observation.images.{camera_key}.jpg")
                report_images[camera_key] = {
                    "feature_key": f"observation.images.{camera_key}",
                    "image_path": image_path,
                    "shape": list(frame.shape),
                    "source": str(config.robot["cameras"][camera_key].get("source", "opencv")),
                }
        finally:
            for camera in cameras.values():
                if camera.is_connected:
                    camera.disconnect()

    report = {
        "task": config.task,
        "camera_mode": _get_camera_mode(config.robot),
        "dry_run": config.dry_run,
        "robot_connected": False,
        "images": report_images,
        "notes": [
            "This check saves exactly one image for each semantic dataset key.",
            "observation.images.wrist keeps the gripper view, observation.images.side keeps the side/front view, and observation.images.overhead keeps the remote overhead view.",
            "camera index 3 is never opened in mixed_zmq mode because only local worker indices 0 and 1 are allowed.",
            "This check does not connect to the SO101 robot bus or teleop.",
        ],
    }
    write_image_only_report(report, output_json=output_json, output_md=output_md)
    return report


def run_recording(config: SO101SmolVLARecordingConfig) -> dict[str, Any]:
    if config.dry_run or config.schema_check_only:
        return run_schema_check(config)

    LOGGER.info("Camera configuration summary before connect:")
    for line in build_camera_config_summary_lines(config):
        LOGGER.info("%s", line)
    with managed_local_zmq_workers(config):
        robot, teleop = instantiate_runtime_objects(config)
        dataset_features = build_dataset_features(robot, use_videos=config.use_videos)
        dataset_root = Path(config.dataset_root)
        dataset_root.parent.mkdir(parents=True, exist_ok=True)
        dataset = LeRobotDataset.create(
            repo_id=config.dataset_repo_id,
            fps=config.fps,
            root=dataset_root,
            robot_type=robot.name,
            features=dataset_features,
            use_videos=config.use_videos,
            image_writer_threads=max(1, len(getattr(robot, "cameras", {}))),
        )
        teleop_action_processor, robot_action_processor, robot_observation_processor = make_default_processors()
        from lerobot.common.control_utils import init_keyboard_listener
        from lerobot.utils.utils import log_say

        listener = None
        recorded_episodes = 0
        try:
            robot.connect()
            if teleop is not None:
                teleop.connect()
            listener, events = init_keyboard_listener()
            while recorded_episodes < config.max_episodes and not events["stop_recording"]:
                if config.manual_episode_start:
                    prompt_manual_episode_start(recorded_episodes, config.max_episodes)
                    run_episode_countdown(recorded_episodes, config.max_episodes, config.episode_time_s)
                log_say(f"Recording episode {recorded_episodes + 1} of {config.max_episodes}")
                record_loop(
                    robot=robot,
                    events=events,
                    fps=config.fps,
                    teleop_action_processor=teleop_action_processor,
                    robot_action_processor=robot_action_processor,
                    robot_observation_processor=robot_observation_processor,
                    dataset=dataset,
                    teleop=teleop,
                    control_time_s=config.episode_time_s,
                    single_task=config.task,
                    display_data=False,
                )
                if events["rerecord_episode"]:
                    dataset.clear_episode_buffer()
                    events["rerecord_episode"] = False
                    continue
                dataset.save_episode()
                recorded_episodes += 1
                if config.manual_episode_start:
                    announce_episode_finished(recorded_episodes - 1, config.max_episodes)
        finally:
            if listener is not None:
                try:
                    listener.stop()
                except Exception as exc:
                    LOGGER.warning("Ignoring keyboard listener stop error during shutdown: %s", exc)
            safe_disconnect_device(teleop, label="teleop")
            safe_disconnect_device(robot, label="robot")
            dataset.finalize()

    return {
        "recorded_episodes": recorded_episodes,
        "dataset_root": str(dataset_root),
        "dataset_repo_id": config.dataset_repo_id,
        "task": config.task,
        "fps": config.fps,
    }


def build_recording_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Record a SmolVLA-ready SO101 sponge-block grasp dataset.")
    parser.add_argument(
        "--config_path",
        default="configs/so101_lab/vla_grasp_dataset/record_sponge_block_v0.json",
        help="Path to the JSON config for the recording plan.",
    )
    parser.add_argument("--task", default=None, help="Optional task string override.")
    parser.add_argument("--dataset_root", default=None, help="Optional dataset root override.")
    parser.add_argument("--dataset_repo_id", default=None, help="Optional dataset repo_id override.")
    parser.add_argument("--max_episodes", type=int, default=None, help="Optional max episode override.")
    parser.add_argument("--episode_time_s", type=int, default=None, help="Optional episode time override.")
    parser.add_argument("--dry_run", type=str_to_bool, default=None, help="Safe mode. Default comes from config.")
    parser.add_argument(
        "--schema_check_only",
        type=str_to_bool,
        default=None,
        help="Only inspect and report the LeRobotDataset feature schema.",
    )
    parser.add_argument(
        "--manual_episode_start",
        type=str_to_bool,
        default=None,
        help="Pause before every episode, wait for ENTER, then count down before recording starts.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = build_recording_parser()
    args = parser.parse_args(argv)
    config = apply_cli_overrides(
        load_recording_config(args.config_path),
        task=args.task,
        dataset_root=args.dataset_root,
        dataset_repo_id=args.dataset_repo_id,
        max_episodes=args.max_episodes,
        episode_time_s=args.episode_time_s,
        dry_run=args.dry_run,
        schema_check_only=args.schema_check_only,
        manual_episode_start=args.manual_episode_start,
    )
    result = run_recording(config)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
