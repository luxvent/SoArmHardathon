"""Add YOLO boxes to LeRobot's live visualization without changing recorded frames."""

import importlib
import logging
import os
import sys
import threading
import time
from typing import Any

import cv2
import numpy as np

from soarmhardathon.yolo_view import DEFAULT_CLASSES, annotate, detect

logger = logging.getLogger(__name__)

COMMANDS = {
    "teleoperate": "lerobot.scripts.lerobot_teleoperate",
    "record": "lerobot.scripts.lerobot_record",
    "rollout": "lerobot.scripts.lerobot_rollout",
    "eval_ema": "soarmhardathon.eval_ema",
}


class _DetectionWorker:
    def __init__(self) -> None:
        self.classes = [
            label.strip()
            for label in os.environ.get("SOARM_YOLO_CLASSES", ",".join(DEFAULT_CLASSES)).split(",")
            if label.strip()
        ]
        self.conf = float(os.environ.get("SOARM_YOLO_CONF", "0.015"))
        self.imgsz = int(os.environ.get("SOARM_YOLO_IMGSZ", "640"))
        self.device = os.environ.get("SOARM_YOLO_DEVICE") or None
        self.model_path = os.environ.get("SOARM_YOLO_MODEL", "yolov8s-worldv2.pt")
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._pending: dict[str, np.ndarray] = {}
        self._detections: dict[str, tuple[float, list]] = {}
        self._last_submit = 0.0
        self._error: Exception | None = None
        self._thread = threading.Thread(target=self._run, name="yolo-overlay", daemon=True)
        self._thread.start()

    def submit(self, frames: dict[str, np.ndarray]) -> dict[str, list]:
        now = time.monotonic()
        with self._lock:
            if self._error is not None:
                raise RuntimeError("YOLO overlay worker failed") from self._error
            if now - self._last_submit >= 0.1:
                self._pending = {key: frame.copy() for key, frame in frames.items()}
                self._last_submit = now
                self._ready.set()
            return {
                key: detections
                for key, (timestamp, detections) in self._detections.items()
                if now - timestamp < 0.75
            }

    def close(self) -> None:
        self._stop.set()
        self._ready.set()
        self._thread.join(timeout=5)
        if self._thread.is_alive():
            raise RuntimeError("YOLO overlay worker did not stop within 5 seconds")
        if self._error is not None:
            raise RuntimeError("YOLO overlay worker failed") from self._error

    def _run(self) -> None:
        try:
            from ultralytics import YOLO

            model = YOLO(self.model_path)
            model.set_classes(self.classes)
            logger.info("YOLO overlay enabled for cameras; classes: %s", self.classes)
            while not self._stop.is_set():
                self._ready.wait()
                self._ready.clear()
                if self._stop.is_set():
                    break
                with self._lock:
                    frames = self._pending
                    self._pending = {}
                for key, frame in frames.items():
                    detections = detect(frame, model, self.conf, self.imgsz, self.device)
                    with self._lock:
                        self._detections[key] = (time.monotonic(), detections)
        except Exception as exc:
            with self._lock:
                self._error = exc
            self._ready.set()


def _image_as_bgr(value: Any) -> tuple[np.ndarray, bool] | None:
    if not isinstance(value, np.ndarray) or value.dtype != np.uint8 or value.ndim != 3:
        return None
    if value.shape[-1] == 3:
        return cv2.cvtColor(value, cv2.COLOR_RGB2BGR), False
    if value.shape[0] == 3:
        hwc = np.transpose(value, (1, 2, 0))
        return cv2.cvtColor(hwc, cv2.COLOR_RGB2BGR), True
    return None


def _annotate_observation(observation: dict[str, Any] | None, worker: _DetectionWorker):
    if not observation:
        return observation

    frames: dict[str, np.ndarray] = {}
    converted: dict[str, tuple[np.ndarray, bool]] = {}
    for key, value in observation.items():
        image = _image_as_bgr(value)
        if image is not None:
            converted[key] = image
            frames[key] = image[0]

    if not frames:
        return observation

    detections_by_camera = worker.submit(frames)
    annotated_observation = observation.copy()
    for key, (frame, is_chw) in converted.items():
        detections = detections_by_camera.get(key)
        if not detections:
            continue
        annotated = cv2.cvtColor(annotate(frame, detections, worker.conf), cv2.COLOR_BGR2RGB)
        annotated_observation[key] = np.transpose(annotated, (2, 0, 1)) if is_chw else annotated
    return annotated_observation


def _install_visualization_overlay(worker: _DetectionWorker) -> None:
    from lerobot.utils import visualization_utils

    original_log = visualization_utils.log_visualization_data

    def log_with_yolo(
        display_mode,
        observation=None,
        action=None,
        compress_images=False,
        policy_step=None,
    ):
        return original_log(
            display_mode,
            observation=_annotate_observation(observation, worker),
            action=action,
            compress_images=compress_images,
            policy_step=policy_step,
        )

    visualization_utils.log_visualization_data = log_with_yolo


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        options = ", ".join(COMMANDS)
        raise SystemExit(f"Usage: python -m soarmhardathon.yolo_stream <{options}> [LeRobot options]")

    command = sys.argv.pop(1)
    worker = _DetectionWorker()
    _install_visualization_overlay(worker)
    try:
        module = importlib.import_module(COMMANDS[command])
        module.main()
    finally:
        worker.close()


if __name__ == "__main__":
    main()
