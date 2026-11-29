"""Inference helpers for the trained Label Studio Ultralytics detector."""

from __future__ import annotations

import argparse
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Dark green for Tea_bag and dark blue for Mug, in OpenCV's BGR channel order.
CLASS_COLORS = {"teabag": (0, 100, 0), "mug": (100, 0, 0)}


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    box: tuple[float, float, float, float]

    @property
    def center(self) -> np.ndarray:
        return (np.array(self.box[:2]) + self.box[2:]) / 2


def canonical_label(name: str) -> str | None:
    """Map the trained model's class names to the labels used by grasp assist."""
    normalized = re.sub(r"[^a-z0-9]", "", name.lower())
    if normalized == "teabag":
        return "teabag"
    if normalized == "mug":
        return "mug"
    return None


def class_label_map(names: dict | list | tuple) -> dict[int, str]:
    items = names.items() if isinstance(names, dict) else enumerate(names)
    labels = {
        int(class_id): label
        for class_id, name in items
        if (label := canonical_label(str(name))) is not None
    }
    if not labels or "teabag" not in labels.values():
        raise ValueError(
            "YOLO checkpoint must include a Tea_bag class; "
            f"found class names {names!r}"
        )
    return labels


def _iou(box_a: tuple[float, ...], box_b: tuple[float, ...]) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


class YoloTeabag:
    """Run the custom ``best.pt`` model and return canonical pixel detections."""

    def __init__(
        self,
        weights: str | Path = "weights/teabag/best.pt",
        imgsz: int = 640,
        confidence: float = 0.55,
        device: str | None = None,
    ):
        self.weights = Path(weights).expanduser()
        if self.weights.suffix.lower() != ".pt" or not self.weights.is_file():
            raise FileNotFoundError(
                f"Expected an existing Ultralytics .pt checkpoint, got {self.weights}"
            )
        if not 0.0 <= confidence <= 1.0:
            raise ValueError(f"confidence must be between 0 and 1, got {confidence}")

        from ultralytics import YOLO

        self.model = YOLO(str(self.weights))
        self.class_labels = class_label_map(self.model.names)
        self.imgsz = imgsz
        self.confidence = confidence
        self.device = device
        logger.info(
            "Loaded YOLO checkpoint %s with classes %s",
            self.weights,
            self.class_labels,
        )

    def detect_bgr(
        self, frame: np.ndarray
    ) -> list[Detection]:
        """Detect in a BGR frame, including overlapping crops for small objects."""
        if (
            not isinstance(frame, np.ndarray)
            or frame.dtype != np.uint8
            or frame.ndim != 3
            or frame.shape[2] != 3
        ):
            raise ValueError("Expected a non-empty 3-channel BGR frame")
        height, width = frame.shape[:2]
        if height == 0 or width == 0:
            raise ValueError("Expected a non-empty 3-channel BGR frame")

        tile_width = max(1, int(width * 0.60))
        tile_height = max(1, int(height * 0.60))
        x_offsets = sorted({0, max(0, width - tile_width)})
        y_offsets = sorted({0, max(0, height - tile_height)})
        crops = [frame]
        offsets = [(0, 0)]
        for y in y_offsets:
            for x in x_offsets:
                if x == 0 and y == 0:
                    continue
                crops.append(frame[y : y + tile_height, x : x + tile_width])
                offsets.append((x, y))

        prediction_kwargs = {
            "source": crops,
            "imgsz": self.imgsz,
            "conf": self.confidence,
            "verbose": False,
        }
        if self.device is not None:
            prediction_kwargs["device"] = self.device
        results = self.model.predict(**prediction_kwargs)

        detections: list[Detection] = []
        for result, (offset_x, offset_y) in zip(results, offsets, strict=True):
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                class_id = int(box.cls.item())
                label = self.class_labels.get(class_id)
                if label is None:
                    continue
                confidence = float(box.conf.item())
                coords = box.xyxy[0].tolist()
                x1, y1, x2, y2 = coords
                detections.append(
                    Detection(
                        label,
                        confidence,
                        (
                            float(x1 + offset_x),
                            float(y1 + offset_y),
                            float(x2 + offset_x),
                            float(y2 + offset_y),
                        ),
                    )
                )

        detections.sort(
            key=lambda detection: (detection.label == "teabag", detection.confidence),
            reverse=True,
        )
        kept: list[Detection] = []
        for detection in detections:
            box = detection.box
            if any(
                _iou(box, other.box) > 0.5 for other in kept
            ):
                continue
            kept.append(detection)
        return kept

    def detect(
        self, rgb_frame: np.ndarray
    ) -> list[Detection]:
        """Detect in an RGB frame (the format used by LeRobot datasets)."""
        if (
            not isinstance(rgb_frame, np.ndarray)
            or rgb_frame.dtype != np.uint8
            or rgb_frame.ndim != 3
            or rgb_frame.shape[2] != 3
            or not rgb_frame.size
        ):
            raise ValueError("Expected RGB uint8 frame in H×W×3 format")
        return self.detect_bgr(cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("weights/teabag/best.pt"))
    parser.add_argument("--source", type=Path, required=True, help="Image or video path")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--confidence", type=float, default=0.55)
    parser.add_argument("--device", help="Ultralytics device, e.g. cpu or 0")
    parser.add_argument("--calibration", type=Path, help="Draw the grasp triangle from TOML")
    args = parser.parse_args()

    detector = YoloTeabag(args.weights, args.imgsz, args.confidence, args.device)
    if args.output.resolve() == args.source.resolve() or args.output.exists():
        parser.error("Specify a new output file that does not already exist")
    config = None
    if args.calibration:
        from soarmhardathon.grasp_assist import GraspConfig

        config = GraspConfig.load(args.calibration)

    def annotate(frame: np.ndarray) -> list[Detection]:
        detections = detector.detect_bgr(frame)
        if config is not None:
            config.check_image(frame)
            triangle = np.rint(config.pixels).astype(np.int32)
            cv2.polylines(frame, [triangle], True, (0, 255, 255), 2)
        for detection in detections:
            x1, y1, x2, y2 = map(round, detection.box)
            color = CLASS_COLORS[detection.label]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.circle(frame, tuple(np.rint(detection.center).astype(int)), 4, color, -1)
            text = f"{detection.label} {detection.confidence:.2f}"
            cv2.putText(frame, text, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        return detections

    image = cv2.imread(str(args.source))
    if image is not None:
        for detection in annotate(image):
            print(f"{detection.label}: {detection.confidence:.2f}, center {detection.center.round(1)}")
        ok, encoded = cv2.imencode(args.output.suffix, image)
        if not ok:
            raise RuntimeError(f"Could not encode output image {args.output}")
        args.output.write_bytes(encoded.tobytes())
        return

    if args.output.suffix.lower() != ".mp4":
        parser.error("For video, specify an .mp4 output file")
    capture = cv2.VideoCapture(str(args.source))
    if not capture.isOpened():
        parser.error(f"Could not read source image or video {args.source}")
    writer = None
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        ok, frame = capture.read()
        if not ok or not np.isfinite(fps) or fps <= 0:
            parser.error(f"Could not read video {args.source}")
        height, width = frame.shape[:2]
        writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f"Could not open output video {args.output}")
        while ok:
            annotate(frame)
            writer.write(frame)
            ok, frame = capture.read()
    finally:
        capture.release()
        if writer is not None:
            writer.release()


if __name__ == "__main__":
    main()
