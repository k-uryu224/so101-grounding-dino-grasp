#!/usr/bin/env python

from __future__ import annotations

import shutil
from abc import ABC, abstractmethod
from pathlib import Path
import time
from typing import Any


class RobotCamera(ABC):
    @abstractmethod
    def capture(self, out_path: str) -> str:
        raise NotImplementedError

    @abstractmethod
    def capture_frame(self):
        raise NotImplementedError

    def diagnostics(self) -> dict[str, Any]:
        return {}


class DummyCameraCapture(RobotCamera):
    def __init__(self, source_path: str | None = None, *, camera_role: str = "unknown") -> None:
        self.source_path = source_path
        self.camera_role = camera_role

    def capture(self, out_path: str) -> str:
        destination = Path(out_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        frame = self.capture_frame()
        _save_frame(destination, frame)
        return str(destination)

    def capture_frame(self):
        candidate = self.source_path
        if candidate is None:
            default_candidate = Path("tests/artifacts/cameras/image_128x128.png")
            if default_candidate.exists():
                candidate = str(default_candidate)

        if candidate is not None and Path(candidate).exists():
            try:
                import cv2
            except ImportError:
                shutil.copyfile(candidate, Path("/tmp") / "dummy_camera_frame.png")
                return _pil_read_rgb(candidate)
            frame = cv2.imread(str(candidate))
            if frame is not None:
                return frame
        return _blank_frame()

    def diagnostics(self) -> dict[str, Any]:
        return {"camera_backend": "dummy", "camera_role": self.camera_role}


class OpenCVCameraCapture(RobotCamera):
    def __init__(
        self,
        device_index: int | str = 0,
        *,
        camera_role: str = "unknown",
        auto_exposure: float | None = None,
        exposure: float | None = None,
        brightness: float | None = None,
        contrast: float | None = None,
        focus: float | None = None,
        auto_focus: float | None = None,
        white_balance_blue_u: float | None = None,
        warmup_frames: int = 5,
        capture_delay_sec: float = 0.03,
    ) -> None:
        self.device_index = device_index
        self.camera_role = camera_role
        self.auto_exposure = auto_exposure
        self.exposure = exposure
        self.brightness = brightness
        self.contrast = contrast
        self.focus = focus
        self.auto_focus = auto_focus
        self.white_balance_blue_u = white_balance_blue_u
        self.warmup_frames = warmup_frames
        self.capture_delay_sec = capture_delay_sec
        self._last_diagnostics: dict[str, Any] = {}

    def capture(self, out_path: str) -> str:
        frame = self.capture_frame()
        destination = Path(out_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        _save_frame(destination, frame)
        return str(destination)

    def capture_frame(self):
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError(
                "OpenCV is not installed. Install opencv-python-headless or use --camera-backend dummy."
            ) from exc

        camera = cv2.VideoCapture(self.device_index)
        self._last_diagnostics = {
            "camera_backend": "opencv",
            "camera_role": self.camera_role,
            "device_index": self.device_index,
            "requested_properties": {
                "auto_exposure": self.auto_exposure,
                "exposure": self.exposure,
                "brightness": self.brightness,
                "contrast": self.contrast,
                "focus": self.focus,
                "auto_focus": self.auto_focus,
                "white_balance_blue_u": self.white_balance_blue_u,
            },
            "applied_properties": {},
            "unsupported_properties": [],
            "warmup_frames": self.warmup_frames,
            "capture_delay_sec": self.capture_delay_sec,
        }
        _apply_property(camera, self._last_diagnostics, cv2.CAP_PROP_AUTO_EXPOSURE, "auto_exposure", self.auto_exposure)
        _apply_property(camera, self._last_diagnostics, cv2.CAP_PROP_EXPOSURE, "exposure", self.exposure)
        _apply_property(camera, self._last_diagnostics, cv2.CAP_PROP_BRIGHTNESS, "brightness", self.brightness)
        _apply_property(camera, self._last_diagnostics, cv2.CAP_PROP_CONTRAST, "contrast", self.contrast)
        if hasattr(cv2, "CAP_PROP_FOCUS"):
            _apply_property(camera, self._last_diagnostics, cv2.CAP_PROP_FOCUS, "focus", self.focus)
        if hasattr(cv2, "CAP_PROP_AUTOFOCUS"):
            _apply_property(camera, self._last_diagnostics, cv2.CAP_PROP_AUTOFOCUS, "auto_focus", self.auto_focus)
        if hasattr(cv2, "CAP_PROP_WHITE_BALANCE_BLUE_U"):
            _apply_property(
                camera,
                self._last_diagnostics,
                cv2.CAP_PROP_WHITE_BALANCE_BLUE_U,
                "white_balance_blue_u",
                self.white_balance_blue_u,
            )
        frame = None
        ok = False
        for _ in range(max(1, self.warmup_frames)):
            ok, frame = camera.read()
            if ok and frame is not None:
                time.sleep(max(0.0, self.capture_delay_sec))
        if ok and frame is not None:
            self._last_diagnostics["frame_shape"] = list(frame.shape)
            self._last_diagnostics["frame_mean_bgr"] = [round(float(channel), 3) for channel in frame.mean(axis=(0, 1))]
        camera.release()
        if not ok or frame is None:
            raise RuntimeError(f"Failed to capture frame from camera index {self.device_index}.")
        return frame

    def diagnostics(self) -> dict[str, Any]:
        return dict(self._last_diagnostics)


class LeRobotCameraCapture(RobotCamera):
    def __init__(self, robot, *, camera_key: str | None = None, camera_role: str = "unknown") -> None:
        self.robot = robot
        self.camera_key = camera_key
        self.camera_role = camera_role

    def capture(self, out_path: str) -> str:
        frame = self.capture_frame()
        destination = Path(out_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        _save_frame(destination, frame)
        return str(destination)

    def capture_frame(self):
        if self.robot is None or not hasattr(self.robot, "get_observation"):
            raise RuntimeError(
                "LeRobotCameraCapture requires a connected robot exposing get_observation()."
            )
        observation = self.robot.get_observation()
        keys = [self.camera_key] if self.camera_key else []
        if not keys:
            keys = [key for key, value in observation.items() if hasattr(value, "shape") and len(getattr(value, "shape", ())) >= 2]
        for key in keys:
            frame = observation.get(key)
            if frame is not None:
                return frame
        raise RuntimeError("No image observation was found for the requested LeRobot camera.")

    def diagnostics(self) -> dict[str, Any]:
        return {
            "camera_backend": "lerobot",
            "camera_role": self.camera_role,
            "camera_key": self.camera_key or "",
        }


class ImageFileOrDirectoryCameraCapture(RobotCamera):
    def __init__(self, source_path: str, *, camera_role: str = "unknown") -> None:
        self.source_path = source_path
        self.camera_role = camera_role

    def capture(self, out_path: str) -> str:
        frame = self.capture_frame()
        destination = Path(out_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        _save_frame(destination, frame)
        return str(destination)

    def capture_frame(self):
        source = Path(self.source_path)
        if not source.exists():
            raise RuntimeError(f"Image source does not exist: {source}")
        image_path = source if source.is_file() else _latest_image_in_directory(source)
        if image_path is None:
            raise RuntimeError(f"No image files were found in directory: {source}")
        return _pil_read_rgb(str(image_path))

    def diagnostics(self) -> dict[str, Any]:
        return {
            "camera_backend": "image_file_or_directory",
            "camera_role": self.camera_role,
            "source_path": self.source_path,
        }


class VLAReceiverCameraCapture(RobotCamera):
    def __init__(
        self,
        *,
        server_address: str,
        port: int = 5555,
        camera_name: str = "zmq_camera",
        camera_role: str = "unknown",
        timeout_ms: int = 5000,
        warmup_s: int = 1,
    ) -> None:
        self.server_address = server_address
        self.port = int(port)
        self.camera_name = camera_name
        self.camera_role = camera_role
        self.timeout_ms = int(timeout_ms)
        self.warmup_s = int(warmup_s)
        self._last_diagnostics: dict[str, Any] = {}

    def capture(self, out_path: str) -> str:
        frame = self.capture_frame()
        destination = Path(out_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        _save_frame(destination, frame)
        return str(destination)

    def capture_frame(self):
        try:
            from lerobot.cameras.configs import ColorMode
            from lerobot.cameras.zmq import ZMQCamera, ZMQCameraConfig
        except ImportError as exc:
            raise RuntimeError("VLA receiver camera capture requires ZMQ camera dependencies.") from exc

        config = ZMQCameraConfig(
            server_address=self.server_address,
            port=self.port,
            camera_name=self.camera_name,
            color_mode=ColorMode.BGR,
            timeout_ms=self.timeout_ms,
            warmup_s=self.warmup_s,
        )
        camera = ZMQCamera(config)
        try:
            camera.connect(warmup=True)
            frame = camera.read()
        finally:
            if camera.is_connected:
                camera.disconnect()

        self._last_diagnostics = {
            "camera_backend": "vla_receiver",
            "camera_role": self.camera_role,
            "server_address": self.server_address,
            "port": self.port,
            "camera_name": self.camera_name,
            "timeout_ms": self.timeout_ms,
            "warmup_s": self.warmup_s,
        }
        if frame is not None and hasattr(frame, "shape"):
            self._last_diagnostics["frame_shape"] = list(frame.shape)
        return frame

    def diagnostics(self) -> dict[str, Any]:
        return dict(self._last_diagnostics)


def _save_frame(destination: Path, frame: Any) -> None:
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("Saving camera frames requires OpenCV.") from exc
    if frame is None:
        raise RuntimeError("Cannot save an empty frame.")
    if not isinstance(frame, np.ndarray):
        raise RuntimeError(f"Unsupported frame type: {type(frame)}")
    cv2.imwrite(str(destination), frame)


def _pil_read_rgb(path: str):
    from PIL import Image
    import numpy as np

    image = Image.open(path).convert("RGB")
    return np.array(image)[:, :, ::-1]


def _blank_frame():
    import numpy as np

    return np.ones((270, 480, 3), dtype=np.uint8) * 255


def _latest_image_in_directory(directory: Path) -> Path | None:
    candidates = sorted(
        (
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
        ),
        key=lambda path: (path.stat().st_mtime, path.name),
    )
    if not candidates:
        return None
    return candidates[-1]


def _apply_property(camera, diagnostics: dict[str, Any], prop_id: int, name: str, value: float | None) -> None:
    if value is None:
        return
    success = bool(camera.set(prop_id, value))
    readback = camera.get(prop_id)
    diagnostics["applied_properties"][name] = {
        "requested": value,
        "set_returned": success,
        "readback": readback,
    }
    if not success:
        diagnostics["unsupported_properties"].append(name)
