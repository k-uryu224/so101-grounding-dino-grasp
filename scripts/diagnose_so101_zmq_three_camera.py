from __future__ import annotations

import argparse
import base64
import json
import logging
import multiprocessing as mp
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Event, Thread
from typing import TYPE_CHECKING, Any

import cv2  # type: ignore

from lerobot.cameras import ColorMode
from lerobot.cameras.zmq import ZMQCamera, ZMQCameraConfig
from lerobot.utils.import_utils import _zmq_available, require_package

if TYPE_CHECKING or _zmq_available:
    import zmq
else:
    zmq = None

LOGGER = logging.getLogger(__name__)

DEFAULT_OUTPUT_DIR = Path("results/so101_lab/vla_grasp_dataset")
DEFAULT_REPORT_JSON = DEFAULT_OUTPUT_DIR / "zmq_three_camera_diagnosis.json"
DEFAULT_REPORT_MD = DEFAULT_OUTPUT_DIR / "zmq_three_camera_diagnosis.md"
DEFAULT_STATUS_DIR = DEFAULT_OUTPUT_DIR / "zmq_worker_status"
DEFAULT_RECORD_FPS = 10
WORKER_READY_TIMEOUT_S = 20.0


@dataclass(frozen=True)
class CameraSpec:
    role: str
    index: int
    port: int
    capture_width: int
    capture_height: int
    capture_fps: int
    publish_fps: int
    record_fps: int
    warmup_s: float


CAMERA_SPECS: dict[str, CameraSpec] = {
    "wrist": CameraSpec(
        role="wrist",
        index=0,
        port=5560,
        capture_width=640,
        capture_height=480,
        capture_fps=30,
        publish_fps=10,
        record_fps=DEFAULT_RECORD_FPS,
        warmup_s=8.0,
    ),
    "side": CameraSpec(
        role="side",
        index=1,
        port=5561,
        capture_width=640,
        capture_height=480,
        capture_fps=30,
        publish_fps=10,
        record_fps=DEFAULT_RECORD_FPS,
        warmup_s=3.0,
    ),
    "overhead": CameraSpec(
        role="overhead",
        index=2,
        port=5562,
        capture_width=640,
        capture_height=480,
        capture_fps=30,
        publish_fps=10,
        record_fps=DEFAULT_RECORD_FPS,
        warmup_s=8.0,
    ),
}


@dataclass
class WorkerStatus:
    role: str
    index: int
    port: int
    capture_width: int
    capture_height: int
    capture_fps: int
    publish_fps: int
    record_fps: int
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


@dataclass
class ClientStatus:
    role: str
    server_port: int
    worker_ready: bool = False
    worker_startup_failed: bool = False
    worker_last_error: str | None = None
    connected: bool = False
    skipped: bool = False
    frames_ok: int = 0
    frames_failed: int = 0
    first_frame_delay_s: float | None = None
    last_image_path: str | None = None
    last_error: str | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diagnose SO101 three-camera capture using 1 raw cv2 worker per camera and 1 ZMQCamera client per stream."
    )
    parser.add_argument("--execute", action="store_true", help="Run worker processes and the parent ZMQ diagnosis.")
    parser.add_argument("--duration_s", type=float, default=60.0, help="How long the parent should read frames.")
    parser.add_argument("--server_address", default="127.0.0.1", help="Address used by parent ZMQCamera clients.")
    parser.add_argument("--output_json", default=str(DEFAULT_REPORT_JSON), help="Diagnosis JSON output path.")
    parser.add_argument("--output_md", default=str(DEFAULT_REPORT_MD), help="Diagnosis Markdown output path.")
    parser.add_argument("--status_dir", default=str(DEFAULT_STATUS_DIR), help="Worker status directory.")
    parser.add_argument(
        "--roles",
        default="wrist,side,overhead",
        help="Comma-separated roles to diagnose. Examples: wrist or wrist,side,overhead",
    )
    parser.add_argument(
        "--print_config",
        action="store_true",
        help="Print the fixed wrist/side/overhead ZMQ camera plan and exit without opening hardware.",
    )
    return parser.parse_args()


def _parse_roles(raw_roles: str) -> list[str]:
    roles = [role.strip() for role in raw_roles.split(",") if role.strip()]
    invalid = [role for role in roles if role not in CAMERA_SPECS]
    if invalid:
        raise ValueError(f"Unsupported roles: {invalid}. Expected subset of {sorted(CAMERA_SPECS)}")
    if not roles:
        raise ValueError("At least one role must be provided.")
    return roles


def _status_path(status_dir: Path, role: str) -> Path:
    return status_dir / f"{role}_status.json"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _save_latest_image(frame: Any, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), frame):
        raise RuntimeError(f"failed to write image to {path}")
    return str(path)


def _encode_bgr_frame(frame: Any) -> str:
    ok, buffer = cv2.imencode(".jpg", frame)
    if not ok:
        raise RuntimeError("failed to encode frame as jpeg")
    return base64.b64encode(buffer).decode("utf-8")


def _make_initial_worker_status(spec: CameraSpec) -> WorkerStatus:
    return WorkerStatus(
        role=spec.role,
        index=spec.index,
        port=spec.port,
        capture_width=spec.capture_width,
        capture_height=spec.capture_height,
        capture_fps=spec.capture_fps,
        publish_fps=spec.publish_fps,
        record_fps=spec.record_fps,
        warmup_s=spec.warmup_s,
    )


def _update_worker_status(status_dir: Path, status: WorkerStatus) -> None:
    _write_json(_status_path(status_dir, status.role), asdict(status))


def _open_capture_lenient(spec: CameraSpec) -> tuple[Any, dict[str, Any]]:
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


def _worker_process(spec: CameraSpec, status_dir: str, output_root: str, stop_flag: Any) -> None:
    require_package("pyzmq", extra="pyzmq-dep", import_name="zmq")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    status_dir_path = Path(status_dir)
    output_root_path = Path(output_root)
    status = _make_initial_worker_status(spec)
    _update_worker_status(status_dir_path, status)

    context: Any = None
    socket: Any = None
    capture: Any = None
    start_time = time.perf_counter()
    last_publish_ts = 0.0
    publish_period_s = 1.0 / max(1, spec.publish_fps)

    try:
        status.startup_stage = "open_capture"
        _update_worker_status(status_dir_path, status)
        capture, actuals = _open_capture_lenient(spec)
        status.opened = True
        status.actual_width = actuals["actual_width"]
        status.actual_height = actuals["actual_height"]
        status.actual_fps = actuals["actual_fps"]

        status.startup_stage = "bind_zmq"
        _update_worker_status(status_dir_path, status)
        context = zmq.Context()
        socket = context.socket(zmq.PUB)
        socket.setsockopt(zmq.SNDHWM, 20)
        socket.setsockopt(zmq.LINGER, 0)
        socket.bind(f"tcp://*:{spec.port}")

        status.server_ready = True
        status.startup_stage = "streaming"
        _update_worker_status(status_dir_path, status)

        while not stop_flag.is_set():
            ok, frame = capture.read()
            if not ok or frame is None:
                status.frames_failed += 1
                status.last_error = "capture.read returned no frame"
                _update_worker_status(status_dir_path, status)
                time.sleep(0.02)
                continue

            now_perf = time.perf_counter()
            if status.first_frame_delay_s is None:
                status.first_frame_delay_s = now_perf - start_time

            if now_perf - last_publish_ts < publish_period_s:
                continue

            try:
                message = {
                    "timestamps": {spec.role: time.time()},
                    "images": {spec.role: _encode_bgr_frame(frame)},
                }
                socket.send_string(json.dumps(message), flags=zmq.NOBLOCK)
                status.frames_ok += 1
                status.last_image_path = _save_latest_image(
                    frame, output_root_path / f"zmq_worker_{spec.role}_latest.jpg"
                )
                last_publish_ts = now_perf
                _update_worker_status(status_dir_path, status)
            except zmq.Again:
                status.frames_failed += 1
                status.last_error = "zmq send would block"
                _update_worker_status(status_dir_path, status)
            except Exception as exc:
                status.frames_failed += 1
                status.last_error = str(exc)
                _update_worker_status(status_dir_path, status)
                time.sleep(0.05)
    except Exception as exc:
        status.startup_failed = True
        status.server_ready = False
        status.last_error = str(exc)
        _update_worker_status(status_dir_path, status)
    finally:
        if capture is not None:
            capture.release()
        if socket is not None:
            socket.close()
        if context is not None:
            context.term()
        _update_worker_status(status_dir_path, status)


def _load_worker_statuses(status_dir: Path, roles: list[str]) -> dict[str, dict[str, Any]]:
    statuses: dict[str, dict[str, Any]] = {}
    for role in roles:
        path = _status_path(status_dir, role)
        if path.exists():
            statuses[role] = json.loads(path.read_text(encoding="utf-8"))
    return statuses


def _wait_for_worker_states(status_dir: Path, roles: list[str], timeout_s: float) -> dict[str, dict[str, Any]]:
    deadline = time.perf_counter() + timeout_s
    latest: dict[str, dict[str, Any]] = {}
    while time.perf_counter() < deadline:
        latest = _load_worker_statuses(status_dir, roles)
        if len(latest) == len(roles):
            if all(status.get("server_ready") or status.get("startup_failed") for status in latest.values()):
                return latest
        time.sleep(0.1)
    return latest


def _client_reader(
    camera: ZMQCamera,
    status: ClientStatus,
    duration_s: float,
    output_root: Path,
    stop_event: Event,
) -> None:
    start_time = time.perf_counter()
    try:
        camera.connect(warmup=True)
        status.connected = True
    except Exception as exc:
        status.last_error = str(exc)
        return

    try:
        deadline = time.perf_counter() + duration_s
        while time.perf_counter() < deadline and not stop_event.is_set():
            try:
                frame = camera.async_read(timeout_ms=1000)
                status.frames_ok += 1
                if status.first_frame_delay_s is None:
                    status.first_frame_delay_s = time.perf_counter() - start_time
                status.last_image_path = _save_latest_image(frame, output_root / f"zmq_client_{status.role}_latest.jpg")
            except Exception as exc:
                status.frames_failed += 1
                status.last_error = str(exc)
    finally:
        if camera.is_connected:
            try:
                camera.disconnect()
            except Exception:
                pass


def _build_dry_report(duration_s: float, server_address: str, roles: list[str]) -> dict[str, Any]:
    return {
        "execute": False,
        "duration_s": duration_s,
        "server_address": server_address,
        "selected_roles": roles,
        "camera_specs": [asdict(CAMERA_SPECS[role]) for role in roles],
        "notes": [
            "This diagnosis never opens camera index 3.",
            "Workers use raw cv2.VideoCapture so unsupported FPS requests do not fail startup by themselves.",
            "capture_fps is separate from publish_fps and record_fps.",
            "Run with --execute to open real cameras and write populated results.",
        ],
        "results": [],
    }


def _build_execute_report(
    duration_s: float,
    server_address: str,
    roles: list[str],
    worker_statuses: dict[str, dict[str, Any]],
    client_statuses: list[ClientStatus],
) -> dict[str, Any]:
    merged_results: list[dict[str, Any]] = []
    for client_status in client_statuses:
        role = client_status.role
        merged_results.append(
            {
                "role": role,
                "spec": asdict(CAMERA_SPECS[role]),
                "worker": worker_statuses.get(role, {}),
                "client": asdict(client_status),
            }
        )
    return {
        "execute": True,
        "duration_s": duration_s,
        "server_address": server_address,
        "selected_roles": roles,
        "camera_specs": [asdict(CAMERA_SPECS[role]) for role in roles],
        "results": merged_results,
        "notes": [
            "Each worker opens exactly one raw cv2.VideoCapture and publishes only its own role over ZMQ.",
            "Parent uses ZMQCamera clients only for workers that reached server_ready=true.",
            "If this still fails after workers are ready, USB / AVFoundation / hardware topology is a stronger suspect than recorder architecture.",
        ],
    }


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# SO101 ZMQ Three-Camera Diagnosis",
        "",
        f"- execute: `{report['execute']}`",
        f"- duration_s: `{report['duration_s']}`",
        f"- server_address: `{report['server_address']}`",
        f"- selected_roles: `{report['selected_roles']}`",
        "",
        "## Camera Specs",
        "",
    ]
    for spec in report["camera_specs"]:
        lines.append(
            f"- `{spec['role']}`: index=`{spec['index']}` port=`{spec['port']}` "
            f"capture=`{spec['capture_width']}x{spec['capture_height']}@{spec['capture_fps']}` "
            f"publish_fps=`{spec['publish_fps']}` record_fps=`{spec['record_fps']}` warmup_s=`{spec['warmup_s']}`"
        )
    lines.extend(["", "## Results", ""])
    if not report["results"]:
        lines.append("- No execution results yet. Run this script with `--execute` to populate them.")
    else:
        for result in report["results"]:
            worker = result["worker"]
            client = result["client"]
            lines.append(
                f"- `{result['role']}` worker_ready=`{worker.get('server_ready')}` startup_failed=`{worker.get('startup_failed')}` "
                f"worker_opened=`{worker.get('opened')}` worker_ok=`{worker.get('frames_ok')}` worker_failed=`{worker.get('frames_failed')}` "
                f"actual=`{worker.get('actual_width')}x{worker.get('actual_height')}` actual_fps=`{worker.get('actual_fps')}` "
                f"client_connected=`{client.get('connected')}` skipped=`{client.get('skipped')}` client_ok=`{client.get('frames_ok')}` "
                f"client_failed=`{client.get('frames_failed')}` first_frame_delay_s=`{client.get('first_frame_delay_s')}` "
                f"last_error=`{client.get('last_error') or worker.get('last_error')}` last_image_path=`{client.get('last_image_path') or worker.get('last_image_path')}`"
            )
    lines.extend(["", "## Notes", ""])
    for note in report["notes"]:
        lines.append(f"- {note}")
    return "\n".join(lines) + "\n"


def _write_report(report: dict[str, Any], output_json: str, output_md: str) -> None:
    _write_json(Path(output_json), report)
    Path(output_md).write_text(_render_markdown(report), encoding="utf-8")


def _print_config(roles: list[str]) -> None:
    print(json.dumps({"camera_specs": [asdict(CAMERA_SPECS[role]) for role in roles]}, ensure_ascii=False, indent=2))


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()
    roles = _parse_roles(args.roles)
    if args.print_config:
        _print_config(roles)
        return 0

    if not args.execute:
        report = _build_dry_report(args.duration_s, args.server_address, roles)
        _write_report(report, args.output_json, args.output_md)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    require_package("pyzmq", extra="pyzmq-dep", import_name="zmq")

    status_dir = Path(args.status_dir)
    status_dir.mkdir(parents=True, exist_ok=True)
    for role in roles:
        path = _status_path(status_dir, role)
        if path.exists():
            path.unlink()

    ctx = mp.get_context("spawn")
    stop_flag = ctx.Event()
    workers: list[mp.Process] = []
    report: dict[str, Any] | None = None
    try:
        for role in roles:
            spec = CAMERA_SPECS[role]
            process = ctx.Process(
                target=_worker_process,
                args=(spec, str(status_dir), str(DEFAULT_OUTPUT_DIR), stop_flag),
                name=f"zmq_worker_{spec.role}",
            )
            process.start()
            workers.append(process)

        worker_statuses = _wait_for_worker_states(status_dir, roles, WORKER_READY_TIMEOUT_S)

        stop_event = Event()
        client_statuses: list[ClientStatus] = []
        reader_threads: list[Thread] = []
        for role in roles:
            spec = CAMERA_SPECS[role]
            worker_status = worker_statuses.get(role, {})
            client_status = ClientStatus(
                role=role,
                server_port=spec.port,
                worker_ready=bool(worker_status.get("server_ready")),
                worker_startup_failed=bool(worker_status.get("startup_failed")),
                worker_last_error=worker_status.get("last_error"),
            )
            client_statuses.append(client_status)

            if not worker_status.get("server_ready"):
                client_status.skipped = True
                if client_status.last_error is None:
                    client_status.last_error = worker_status.get("last_error") or "worker not ready"
                continue

            camera = ZMQCamera(
                ZMQCameraConfig(
                    server_address=args.server_address,
                    port=spec.port,
                    camera_name=spec.role,
                    width=spec.capture_width,
                    height=spec.capture_height,
                    fps=spec.publish_fps,
                    timeout_ms=5000,
                    warmup_s=max(1, int(spec.warmup_s)),
                    color_mode=ColorMode.BGR,
                )
            )
            thread = Thread(
                target=_client_reader,
                args=(camera, client_status, args.duration_s, DEFAULT_OUTPUT_DIR, stop_event),
                name=f"zmq_client_{spec.role}",
                daemon=True,
            )
            thread.start()
            reader_threads.append(thread)

        for thread in reader_threads:
            thread.join()
        stop_event.set()
        worker_statuses = _load_worker_statuses(status_dir, roles)
        report = _build_execute_report(args.duration_s, args.server_address, roles, worker_statuses, client_statuses)
    finally:
        stop_flag.set()
        for process in workers:
            process.join(timeout=5.0)

    if report is None:
        report = _build_dry_report(args.duration_s, args.server_address, roles)
    _write_report(report, args.output_json, args.output_md)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
