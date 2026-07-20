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
DEFAULT_REPORT_JSON = DEFAULT_OUTPUT_DIR / "mixed_zmq_three_camera_diagnosis.json"
DEFAULT_REPORT_MD = DEFAULT_OUTPUT_DIR / "mixed_zmq_three_camera_diagnosis.md"
DEFAULT_STATUS_DIR = DEFAULT_OUTPUT_DIR / "mixed_zmq_local_worker_status"
LOCAL_WORKER_READY_TIMEOUT_S = 20.0


@dataclass(frozen=True)
class LocalWorkerSpec:
    role: str
    index: int
    port: int
    capture_width: int
    capture_height: int
    capture_fps: int
    publish_fps: int
    warmup_s: float


LOCAL_WORKERS: dict[str, LocalWorkerSpec] = {
    "wrist": LocalWorkerSpec(
        role="wrist",
        index=1,
        port=5560,
        capture_width=640,
        capture_height=480,
        capture_fps=30,
        publish_fps=10,
        warmup_s=5.0,
    ),
    "side": LocalWorkerSpec(
        role="side",
        index=0,
        port=5561,
        capture_width=640,
        capture_height=480,
        capture_fps=30,
        publish_fps=10,
        warmup_s=5.0,
    ),
}


@dataclass(frozen=True)
class RemoteCameraSpec:
    role: str
    host: str
    port: int
    camera_name: str
    width: int
    height: int
    fps: int
    warmup_s: int


@dataclass
class WorkerStatus:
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


@dataclass
class CameraResult:
    role: str
    source: str
    frames_ok: int = 0
    frames_failed: int = 0
    first_frame_delay_s: float | None = None
    last_image_path: str | None = None
    actual_width: int | None = None
    actual_height: int | None = None
    actual_fps: float | None = None
    last_error: str | None = None
    connected: bool = False
    skipped: bool = False
    worker_ready: bool | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diagnose mixed local USB + remote ZMQ three-camera capture for SO101."
    )
    parser.add_argument("--remote-overhead-host", default="192.168.11.3", help="Remote overhead ZMQ host.")
    parser.add_argument("--remote-overhead-port", type=int, default=5562, help="Remote overhead ZMQ port.")
    parser.add_argument("--duration_s", type=float, default=60.0, help="How long to run the parent read diagnosis.")
    parser.add_argument("--execute", action="store_true", help="Run local workers and parent ZMQ clients.")
    parser.add_argument("--output_json", default=str(DEFAULT_REPORT_JSON), help="Diagnosis JSON output path.")
    parser.add_argument("--output_md", default=str(DEFAULT_REPORT_MD), help="Diagnosis Markdown output path.")
    parser.add_argument("--status_dir", default=str(DEFAULT_STATUS_DIR), help="Local worker status directory.")
    return parser.parse_args()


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


def _make_worker_status(spec: LocalWorkerSpec) -> WorkerStatus:
    return WorkerStatus(
        role=spec.role,
        index=spec.index,
        port=spec.port,
        capture_width=spec.capture_width,
        capture_height=spec.capture_height,
        capture_fps=spec.capture_fps,
        publish_fps=spec.publish_fps,
        warmup_s=spec.warmup_s,
    )


def _update_worker_status(status_dir: Path, status: WorkerStatus) -> None:
    _write_json(_status_path(status_dir, status.role), asdict(status))


def _open_capture_lenient(spec: LocalWorkerSpec) -> tuple[Any, dict[str, Any]]:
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


def _local_worker_process(spec: LocalWorkerSpec, status_dir: str, output_root: str, stop_flag: Any) -> None:
    require_package("pyzmq", extra="pyzmq-dep", import_name="zmq")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    status_dir_path = Path(status_dir)
    output_root_path = Path(output_root)
    status = _make_worker_status(spec)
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
        socket.bind(f"tcp://127.0.0.1:{spec.port}")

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
                    frame, output_root_path / f"mixed_local_worker_{spec.role}_latest.jpg"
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


def _load_worker_statuses(status_dir: Path) -> dict[str, dict[str, Any]]:
    statuses: dict[str, dict[str, Any]] = {}
    for role in LOCAL_WORKERS:
        path = _status_path(status_dir, role)
        if path.exists():
            statuses[role] = json.loads(path.read_text(encoding="utf-8"))
    return statuses


def _wait_for_local_worker_states(status_dir: Path, timeout_s: float) -> dict[str, dict[str, Any]]:
    deadline = time.perf_counter() + timeout_s
    latest: dict[str, dict[str, Any]] = {}
    while time.perf_counter() < deadline:
        latest = _load_worker_statuses(status_dir)
        if len(latest) == len(LOCAL_WORKERS):
            if all(status.get("server_ready") or status.get("startup_failed") for status in latest.values()):
                return latest
        time.sleep(0.1)
    return latest


def _camera_client_reader(
    camera: ZMQCamera,
    result: CameraResult,
    duration_s: float,
    output_root: Path,
    stop_event: Event,
) -> None:
    start_time = time.perf_counter()
    try:
        camera.connect(warmup=True)
        result.connected = True
    except Exception as exc:
        result.last_error = str(exc)
        return

    try:
        deadline = time.perf_counter() + duration_s
        while time.perf_counter() < deadline and not stop_event.is_set():
            try:
                frame = camera.async_read(timeout_ms=1000)
                result.frames_ok += 1
                if result.first_frame_delay_s is None:
                    result.first_frame_delay_s = time.perf_counter() - start_time
                result.last_image_path = _save_latest_image(
                    frame, output_root / f"mixed_client_{result.role}_latest.jpg"
                )
            except Exception as exc:
                result.frames_failed += 1
                result.last_error = str(exc)
    finally:
        if camera.is_connected:
            try:
                camera.disconnect()
            except Exception:
                pass


def _build_remote_spec(args: argparse.Namespace) -> RemoteCameraSpec:
    return RemoteCameraSpec(
        role="overhead",
        host=args.remote_overhead_host,
        port=args.remote_overhead_port,
        camera_name="overhead",
        width=640,
        height=480,
        fps=10,
        warmup_s=3,
    )


def _build_dry_report(args: argparse.Namespace) -> dict[str, Any]:
    remote_spec = _build_remote_spec(args)
    return {
        "execute": False,
        "duration_s": args.duration_s,
        "local_workers": [asdict(spec) for spec in LOCAL_WORKERS.values()],
        "remote_overhead": asdict(remote_spec),
        "notes": [
            "This diagnosis never opens camera index 3.",
            "Earlier mixed diagnosis runs had side and wrist swapped on the main Mac; this mapping is corrected here.",
            "side is local USB index 0 on the main Mac, and wrist is local USB index 1.",
            "overhead is read from the remote ZMQ server rather than opened locally.",
            "Run with --execute to launch local workers and connect all three ZMQCamera clients.",
        ],
        "results": [],
    }


def _build_execute_report(
    args: argparse.Namespace,
    worker_statuses: dict[str, dict[str, Any]],
    results: list[CameraResult],
) -> dict[str, Any]:
    remote_spec = _build_remote_spec(args)
    result_payloads: list[dict[str, Any]] = []
    for result in results:
        payload = asdict(result)
        if result.role in worker_statuses:
            payload["worker"] = worker_statuses[result.role]
        result_payloads.append(payload)

    return {
        "execute": True,
        "duration_s": args.duration_s,
        "local_workers": [asdict(spec) for spec in LOCAL_WORKERS.values()],
        "remote_overhead": asdict(remote_spec),
        "results": result_payloads,
        "notes": [
            "Earlier mixed diagnosis runs had side and wrist swapped on the main Mac; this execute report uses the corrected mapping.",
            "Local side is published from main-Mac USB index 0 over loopback ZMQ, and local wrist is published from USB index 1.",
            "Remote overhead is consumed directly from the other Mac over ZMQ.",
            "If all three have frames_ok > 0, the mixed local+remote three-camera plan is viable.",
        ],
    }


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# SO101 Mixed ZMQ Three-Camera Diagnosis",
        "",
        f"- execute: `{report['execute']}`",
        f"- duration_s: `{report['duration_s']}`",
        "",
        "## Local Workers",
        "",
    ]
    for spec in report["local_workers"]:
        lines.append(
            f"- `{spec['role']}`: index=`{spec['index']}` port=`{spec['port']}` "
            f"capture=`{spec['capture_width']}x{spec['capture_height']}@{spec['capture_fps']}` "
            f"publish_fps=`{spec['publish_fps']}`"
        )
    remote = report["remote_overhead"]
    lines.extend(
        [
            "",
            "## Remote Overhead",
            "",
            f"- `overhead`: host=`{remote['host']}` port=`{remote['port']}` camera_name=`{remote['camera_name']}`",
            "",
            "## Results",
            "",
        ]
    )
    if not report["results"]:
        lines.append("- No execution results yet. Run with `--execute` to populate them.")
    else:
        for result in report["results"]:
            lines.append(
                f"- `{result['role']}` source=`{result['source']}` frames_ok=`{result['frames_ok']}` "
                f"frames_failed=`{result['frames_failed']}` first_frame_delay_s=`{result['first_frame_delay_s']}` "
                f"actual=`{result['actual_width']}x{result['actual_height']}` actual_fps=`{result['actual_fps']}` "
                f"last_error=`{result['last_error']}` last_image_path=`{result['last_image_path']}`"
            )
    lines.extend(["", "## Notes", ""])
    for note in report["notes"]:
        lines.append(f"- {note}")
    return "\n".join(lines) + "\n"


def _write_report(report: dict[str, Any], output_json: str, output_md: str) -> None:
    _write_json(Path(output_json), report)
    Path(output_md).write_text(_render_markdown(report), encoding="utf-8")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()
    if not args.execute:
        report = _build_dry_report(args)
        _write_report(report, args.output_json, args.output_md)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    require_package("pyzmq", extra="pyzmq-dep", import_name="zmq")

    status_dir = Path(args.status_dir)
    status_dir.mkdir(parents=True, exist_ok=True)
    for role in LOCAL_WORKERS:
        path = _status_path(status_dir, role)
        if path.exists():
            path.unlink()

    ctx = mp.get_context("spawn")
    stop_flag = ctx.Event()
    workers: list[mp.Process] = []
    report: dict[str, Any] | None = None
    try:
        for spec in LOCAL_WORKERS.values():
            process = ctx.Process(
                target=_local_worker_process,
                args=(spec, str(status_dir), str(DEFAULT_OUTPUT_DIR), stop_flag),
                name=f"mixed_local_worker_{spec.role}",
            )
            process.start()
            workers.append(process)

        worker_statuses = _wait_for_local_worker_states(status_dir, LOCAL_WORKER_READY_TIMEOUT_S)

        remote_spec = _build_remote_spec(args)
        results = [
            CameraResult(role="wrist", source="local_usb"),
            CameraResult(role="side", source="local_usb"),
            CameraResult(role="overhead", source="remote_zmq"),
        ]

        stop_event = Event()
        reader_threads: list[Thread] = []

        for result in results:
            if result.role in LOCAL_WORKERS:
                worker_status = worker_statuses.get(result.role, {})
                result.worker_ready = bool(worker_status.get("server_ready"))
                if not worker_status.get("server_ready"):
                    result.skipped = True
                    result.last_error = worker_status.get("last_error") or "local worker not ready"
                    result.actual_width = worker_status.get("actual_width")
                    result.actual_height = worker_status.get("actual_height")
                    result.actual_fps = worker_status.get("actual_fps")
                    result.last_image_path = worker_status.get("last_image_path")
                    continue

                spec = LOCAL_WORKERS[result.role]
                result.actual_width = worker_status.get("actual_width")
                result.actual_height = worker_status.get("actual_height")
                result.actual_fps = worker_status.get("actual_fps")
                camera = ZMQCamera(
                    ZMQCameraConfig(
                        server_address="127.0.0.1",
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
            else:
                camera = ZMQCamera(
                    ZMQCameraConfig(
                        server_address=remote_spec.host,
                        port=remote_spec.port,
                        camera_name=remote_spec.camera_name,
                        width=remote_spec.width,
                        height=remote_spec.height,
                        fps=remote_spec.fps,
                        timeout_ms=5000,
                        warmup_s=remote_spec.warmup_s,
                        color_mode=ColorMode.BGR,
                    )
                )

            thread = Thread(
                target=_camera_client_reader,
                args=(camera, result, args.duration_s, DEFAULT_OUTPUT_DIR, stop_event),
                name=f"mixed_client_{result.role}",
                daemon=True,
            )
            thread.start()
            reader_threads.append(thread)

        for thread in reader_threads:
            thread.join()
        stop_event.set()

        worker_statuses = _load_worker_statuses(status_dir)
        for result in results:
            if result.role in worker_statuses:
                worker_status = worker_statuses[result.role]
                if result.actual_width is None:
                    result.actual_width = worker_status.get("actual_width")
                if result.actual_height is None:
                    result.actual_height = worker_status.get("actual_height")
                if result.actual_fps is None:
                    result.actual_fps = worker_status.get("actual_fps")
                if result.last_image_path is None:
                    result.last_image_path = worker_status.get("last_image_path")
                if result.last_error is None and worker_status.get("last_error"):
                    result.last_error = worker_status.get("last_error")

        report = _build_execute_report(args, worker_statuses, results)
    finally:
        stop_flag.set()
        for process in workers:
            process.join(timeout=5.0)

    if report is None:
        report = _build_dry_report(args)
    _write_report(report, args.output_json, args.output_md)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
