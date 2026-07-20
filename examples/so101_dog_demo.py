#!/usr/bin/env python3
"""
Small "robot dog" demo for an SO-101 follower arm with two OpenCV cameras.

The demo treats the arm pose at startup as the neutral "sit" pose. All motions are
small offsets around that pose, which makes the script much safer than commanding
absolute angles copied from another arm.

Camera convention used here:
  - external camera: camera 1, sees the arm and the human hand
  - wrist camera: camera 0, mounted near the gripper

Example:
    uv run python examples/so101_dog_demo.py \
        --port /dev/tty.usbmodem58760431541 \
        --id my_awesome_follower_arm \
        --show
"""

from __future__ import annotations

import argparse
import logging
import math
import platform
import time
from dataclasses import dataclass
from enum import StrEnum

import cv2
import numpy as np
from numpy.typing import NDArray

from lerobot.cameras import ColorMode, Cv2Backends
from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from lerobot.utils.robot_utils import precise_sleep

logger = logging.getLogger(__name__)

JOINT_NAMES = (
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
)

GRIPPER_NAME = "gripper.pos"


class Mood(StrEnum):
    IDLE = "idle"
    CURIOUS = "curious"
    SHAKE = "shake"


@dataclass
class Detection:
    found: bool
    center_x: float = 0.5
    center_y: float = 0.5
    area_ratio: float = 0.0
    confidence: float = 0.0
    bbox: tuple[int, int, int, int] | None = None


@dataclass
class DogDemoConfig:
    port: str
    robot_id: str | None
    external_camera: int
    wrist_camera: int
    width: int
    height: int
    fps: int
    backend: Cv2Backends
    show: bool
    dry_run: bool
    control_hz: float
    max_relative_target: float
    pan_gain: float
    lift_sign: float
    elbow_sign: float
    duration_s: float | None


class SkinHandDetector:
    """Simple no-download hand cue detector using skin-color masks and contour shape."""

    def __init__(self) -> None:
        self._kernel = np.ones((5, 5), np.uint8)

    def detect(self, frame_bgr: NDArray[np.uint8]) -> Detection:
        height, width = frame_bgr.shape[:2]
        blurred = cv2.GaussianBlur(frame_bgr, (5, 5), 0)

        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        ycrcb = cv2.cvtColor(blurred, cv2.COLOR_BGR2YCrCb)

        hsv_mask_1 = cv2.inRange(hsv, np.array([0, 35, 45]), np.array([25, 255, 255]))
        hsv_mask_2 = cv2.inRange(hsv, np.array([160, 35, 45]), np.array([179, 255, 255]))
        ycrcb_mask = cv2.inRange(ycrcb, np.array([0, 133, 77]), np.array([255, 173, 127]))
        mask = cv2.bitwise_and(cv2.bitwise_or(hsv_mask_1, hsv_mask_2), ycrcb_mask)

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return Detection(False)

        contour = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(contour))
        area_ratio = area / float(width * height)
        if area_ratio < 0.008:
            return Detection(False, area_ratio=area_ratio)

        x, y, w, h = cv2.boundingRect(contour)
        extent = area / float(max(w * h, 1))
        aspect = w / float(max(h, 1))
        hull = cv2.convexHull(contour)
        hull_area = float(cv2.contourArea(hull))
        solidity = area / max(hull_area, 1.0)

        plausible_shape = 0.35 <= extent <= 0.95 and 0.25 <= aspect <= 2.8 and solidity > 0.45
        if not plausible_shape:
            return Detection(False, area_ratio=area_ratio, bbox=(x, y, w, h))

        center_x = (x + w * 0.5) / width
        center_y = (y + h * 0.5) / height
        confidence = min(1.0, area_ratio / 0.08) * min(1.0, solidity / 0.85)
        return Detection(True, center_x, center_y, area_ratio, confidence, (x, y, w, h))


class DogBrain:
    def __init__(self, config: DogDemoConfig, neutral_pose: dict[str, float]) -> None:
        self.config = config
        self.neutral_pose = neutral_pose
        self.last_cue_time = 0.0
        self.shake_started_at: float | None = None

    def update(self, now: float, hand: Detection, wrist_contact: Detection) -> tuple[Mood, dict[str, float]]:
        if hand.found and hand.confidence > 0.2:
            self.last_cue_time = now

        if self.shake_started_at is not None:
            elapsed = now - self.shake_started_at
            if elapsed < 5.0:
                return Mood.SHAKE, self._shake_pose(elapsed, hand)
            self.shake_started_at = None

        if now - self.last_cue_time < 0.7:
            self.shake_started_at = now
            return Mood.SHAKE, self._shake_pose(0.0, hand)

        if wrist_contact.found and wrist_contact.area_ratio > 0.05:
            return Mood.CURIOUS, self._curious_pose(now)

        return Mood.IDLE, self._idle_pose(now, hand)

    def _idle_pose(self, now: float, hand: Detection) -> dict[str, float]:
        wag = math.sin(now * 2.0 * math.pi * 1.7)
        breathe = math.sin(now * 2.0 * math.pi * 0.35)
        pan_track = 0.0
        if hand.found:
            pan_track = np.clip((0.5 - hand.center_x) * self.config.pan_gain, -16.0, 16.0)

        return self._pose_with_offsets(
            {
                "shoulder_pan.pos": float(pan_track + 3.0 * math.sin(now * 0.9)),
                "shoulder_lift.pos": float(self.config.lift_sign * 1.5 * breathe),
                "elbow_flex.pos": float(self.config.elbow_sign * -1.5 * breathe),
                "wrist_flex.pos": float(4.0 * math.sin(now * 1.2)),
                "wrist_roll.pos": float(14.0 * wag),
                "gripper.pos": 16.0 + 3.0 * max(wag, 0.0),
            }
        )

    def _curious_pose(self, now: float) -> dict[str, float]:
        sniff = math.sin(now * 2.0 * math.pi * 2.5)
        return self._pose_with_offsets(
            {
                "shoulder_pan.pos": 0.0,
                "shoulder_lift.pos": self.config.lift_sign * -4.0,
                "elbow_flex.pos": self.config.elbow_sign * 7.0,
                "wrist_flex.pos": 7.0 * sniff,
                "wrist_roll.pos": 8.0 * math.sin(now * 2.0 * math.pi * 3.2),
                "gripper.pos": 22.0 + 4.0 * max(sniff, 0.0),
            }
        )

    def _shake_pose(self, elapsed: float, hand: Detection) -> dict[str, float]:
        pan_track = 0.0
        if hand.found:
            pan_track = np.clip((0.5 - hand.center_x) * self.config.pan_gain, -18.0, 18.0)

        paw_pump = math.sin(elapsed * 2.0 * math.pi * 1.8)
        if elapsed < 0.8:
            phase = elapsed / 0.8
            lift = -6.0 * phase
            elbow = 8.0 * phase
            wrist = 10.0 * phase
        elif elapsed < 3.8:
            lift = -8.0 + 2.0 * paw_pump
            elbow = 15.0 + 4.0 * paw_pump
            wrist = 18.0 + 8.0 * paw_pump
        else:
            phase = max(0.0, 1.0 - (elapsed - 3.8) / 1.2)
            lift = -8.0 * phase
            elbow = 15.0 * phase
            wrist = 18.0 * phase

        return self._pose_with_offsets(
            {
                "shoulder_pan.pos": float(pan_track),
                "shoulder_lift.pos": float(self.config.lift_sign * lift),
                "elbow_flex.pos": float(self.config.elbow_sign * elbow),
                "wrist_flex.pos": float(wrist),
                "wrist_roll.pos": float(12.0 * math.sin(elapsed * 2.0 * math.pi * 2.4)),
                "gripper.pos": 28.0,
            }
        )

    def _pose_with_offsets(self, offsets: dict[str, float]) -> dict[str, float]:
        pose = dict(self.neutral_pose)
        for joint, offset in offsets.items():
            if joint == GRIPPER_NAME:
                pose[joint] = float(np.clip(offset, 5.0, 95.0))
            else:
                pose[joint] = float(pose[joint] + offset)
        return pose


def parse_backend(value: str) -> Cv2Backends:
    normalized = value.strip().upper()
    if normalized == "AUTO":
        return Cv2Backends.AVFOUNDATION if platform.system() == "Darwin" else Cv2Backends.ANY
    try:
        return Cv2Backends[normalized]
    except KeyError as exc:
        choices = ", ".join(["auto", *[backend.name.lower() for backend in Cv2Backends]])
        raise argparse.ArgumentTypeError(f"backend must be one of: {choices}") from exc


def parse_args() -> DogDemoConfig:
    parser = argparse.ArgumentParser(description="SO-101 robot dog demo with two OpenCV cameras.")
    parser.add_argument(
        "--port",
        required=True,
        help="SO-101 follower serial port, e.g. /dev/tty.usbmodem...",
    )
    parser.add_argument(
        "--id",
        dest="robot_id",
        default="so101_dog_demo",
        help="Calibration id for this arm.",
    )
    parser.add_argument(
        "--external-camera",
        type=int,
        default=1,
        help="Camera that sees the arm and your hand.",
    )
    parser.add_argument("--wrist-camera", type=int, default=0, help="Camera mounted near the gripper.")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--backend", type=parse_backend, default=parse_backend("auto"))
    parser.add_argument("--show", action="store_true", help="Show annotated camera windows.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run vision and print poses without moving motors.",
    )
    parser.add_argument("--control-hz", type=float, default=20.0)
    parser.add_argument("--max-relative-target", type=float, default=4.0)
    parser.add_argument("--pan-gain", type=float, default=42.0)
    parser.add_argument("--lift-sign", type=float, choices=(-1.0, 1.0), default=1.0)
    parser.add_argument("--elbow-sign", type=float, choices=(-1.0, 1.0), default=1.0)
    parser.add_argument("--duration-s", type=float, default=None, help="Stop automatically after N seconds.")
    args = parser.parse_args()

    return DogDemoConfig(
        port=args.port,
        robot_id=args.robot_id,
        external_camera=args.external_camera,
        wrist_camera=args.wrist_camera,
        width=args.width,
        height=args.height,
        fps=args.fps,
        backend=args.backend,
        show=args.show,
        dry_run=args.dry_run,
        control_hz=args.control_hz,
        max_relative_target=args.max_relative_target,
        pan_gain=args.pan_gain,
        lift_sign=args.lift_sign,
        elbow_sign=args.elbow_sign,
        duration_s=args.duration_s,
    )


def make_robot(config: DogDemoConfig) -> SO101Follower:
    cameras = {
        "wrist": OpenCVCameraConfig(
            index_or_path=config.wrist_camera,
            fps=config.fps,
            width=config.width,
            height=config.height,
            color_mode=ColorMode.BGR,
            backend=config.backend,
        ),
        "external": OpenCVCameraConfig(
            index_or_path=config.external_camera,
            fps=config.fps,
            width=config.width,
            height=config.height,
            color_mode=ColorMode.BGR,
            backend=config.backend,
        ),
    }
    robot_config = SO101FollowerConfig(
        port=config.port,
        id=config.robot_id,
        cameras=cameras,
        max_relative_target=config.max_relative_target,
        use_degrees=True,
    )
    return SO101Follower(robot_config)


def extract_pose(observation: dict[str, object]) -> dict[str, float]:
    return {joint: float(observation[joint]) for joint in JOINT_NAMES}


def blend_pose(current: dict[str, float], target: dict[str, float], alpha: float) -> dict[str, float]:
    return {joint: float(current[joint] + (target[joint] - current[joint]) * alpha) for joint in JOINT_NAMES}


def annotate(frame: NDArray[np.uint8], detection: Detection, label: str, mood: Mood) -> NDArray[np.uint8]:
    canvas = frame.copy()
    if detection.bbox is not None:
        x, y, w, h = detection.bbox
        color = (0, 220, 0) if detection.found else (0, 160, 255)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)
    cv2.putText(
        canvas,
        f"{label} mood={mood.value} conf={detection.confidence:.2f} area={detection.area_ratio:.2f}",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


def send_pose(robot: SO101Follower, pose: dict[str, float]) -> dict[str, float]:
    sent_pose = robot.send_action(pose)
    return {joint: float(sent_pose[joint]) for joint in JOINT_NAMES}


def return_to_neutral(
    robot: SO101Follower,
    current_pose: dict[str, float],
    neutral_pose: dict[str, float],
    control_hz: float,
) -> None:
    steps = max(1, int(control_hz * 1.2))
    for step in range(steps):
        alpha = (step + 1) / steps
        current_pose = send_pose(robot, blend_pose(current_pose, neutral_pose, alpha))
        precise_sleep(1.0 / control_hz)


def run() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    config = parse_args()
    hand_detector = SkinHandDetector()

    logger.info("Connecting to SO-101 on %s", config.port)
    robot = make_robot(config)
    robot.connect()
    last_command = extract_pose(robot.get_observation())
    brain = DogBrain(config, neutral_pose=last_command)

    logger.info("Neutral dog pose captured from current arm position.")
    logger.info("Raise an open hand in camera %s to trigger shake-paw.", config.external_camera)
    logger.info("Press q in a camera window or Ctrl-C in the terminal to stop.")

    start_time = time.perf_counter()
    next_tick = start_time
    try:
        while True:
            now = time.perf_counter()
            if config.duration_s is not None and now - start_time >= config.duration_s:
                break

            observation = robot.get_observation()
            external_frame = observation["external"]
            wrist_frame = observation["wrist"]
            if not isinstance(external_frame, np.ndarray) or not isinstance(wrist_frame, np.ndarray):
                raise TypeError("Camera observations must be numpy arrays.")

            hand = hand_detector.detect(external_frame)
            wrist_contact = hand_detector.detect(wrist_frame)
            mood, target_pose = brain.update(now, hand, wrist_contact)

            last_command = blend_pose(last_command, target_pose, alpha=0.35)
            if config.dry_run:
                logger.info("%s", {joint: round(last_command[joint], 1) for joint in JOINT_NAMES})
            else:
                last_command = send_pose(robot, last_command)

            if config.show:
                try:
                    cv2.imshow("external camera 1", annotate(external_frame, hand, "external", mood))
                    cv2.imshow("wrist camera 0", annotate(wrist_frame, wrist_contact, "wrist", mood))
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                except cv2.error as exc:
                    logger.warning("OpenCV GUI is unavailable; continuing without --show (%s)", exc)
                    config.show = False

            next_tick += 1.0 / config.control_hz
            precise_sleep(max(0.0, next_tick - time.perf_counter()))
    except KeyboardInterrupt:
        logger.info("Stopping.")
    finally:
        try:
            if not config.dry_run:
                return_to_neutral(robot, last_command, brain.neutral_pose, config.control_hz)
        finally:
            robot.disconnect()
            if config.show:
                cv2.destroyAllWindows()


if __name__ == "__main__":
    run()
