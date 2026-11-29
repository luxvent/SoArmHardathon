"""YOLO11 ONNX detection for a fixed overhead camera."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np


CLASSES = ("teabag", "mug")


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    box: tuple[float, float, float, float]

    @property
    def center(self) -> np.ndarray:
        return (np.array(self.box[:2]) + self.box[2:]) / 2


class YoloTeabag:
    def __init__(self, weights: Path, image_size: int = 640, confidence: float = 0.60):
        import cv2

        if weights.suffix.lower() != ".onnx" or not weights.is_file():
            raise ValueError(f"Укажите существующий файл весов ONNX: {weights}")
        if image_size <= 0 or image_size % 32 or not 0 < confidence <= 1:
            raise ValueError("imgsz должен быть кратен 32, confidence — в (0, 1]")
        self.cv2 = cv2
        self.net = cv2.dnn.readNetFromONNX(np.frombuffer(weights.read_bytes(), dtype=np.uint8))
        self.image_size = image_size
        self.confidence = confidence
        self.detect(np.zeros((image_size, image_size, 3), dtype=np.uint8))

    def detect(self, rgb: np.ndarray) -> list[Detection]:
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size:
            raise ValueError("Камера должна возвращать RGB uint8 в формате H×W×3")
        cv2, size = self.cv2, self.image_size
        height, width = rgb.shape[:2]
        scale = size / max(width, height)
        resized_width = max(1, round(width * scale))
        resized_height = max(1, round(height * scale))
        left, top = (size - resized_width) // 2, (size - resized_height) // 2
        image = np.full((size, size, 3), 114, dtype=np.uint8)
        image[top:top + resized_height, left:left + resized_width] = cv2.resize(
            rgb, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR
        )
        self.net.setInput(cv2.dnn.blobFromImage(image, 1 / 255, (size, size)))
        output = self.net.forward()
        if output.ndim != 3 or output.shape[:2] != (1, 4 + len(CLASSES)):
            raise ValueError(f"Ожидается YOLO11 detect с двумя классами и nms=False, получено {output.shape}")

        rows = output[0].T
        rows = rows[np.isfinite(rows).all(axis=1)]
        labels = rows[:, 4:].argmax(axis=1)
        scores = rows[:, 4:].max(axis=1)
        eligible = (scores >= self.confidence) & (rows[:, 2:4] > 0).all(axis=1)
        detections = []
        for class_id, label in enumerate(CLASSES):
            selected = eligible & (labels == class_id)
            boxes = rows[selected, :4].copy()
            boxes[:, :2] -= boxes[:, 2:] / 2
            class_scores = scores[selected]
            if not len(boxes):
                continue
            indices = cv2.dnn.NMSBoxes(boxes.tolist(), class_scores.tolist(), 0.0, 0.45)
            for index in np.asarray(indices, dtype=int).ravel():
                x, y, w, h = boxes[index]
                x1, x2 = np.clip((np.array([x, x + w]) - left) * width / resized_width, 0, width - 1)
                y1, y2 = np.clip((np.array([y, y + h]) - top) * height / resized_height, 0, height - 1)
                if x1 < x2 and y1 < y2:
                    detections.append(Detection(label, float(class_scores[index]), (x1, y1, x2, y2)))
        return sorted(detections, key=lambda result: result.confidence, reverse=True)


def main() -> None:
    import cv2

    parser = argparse.ArgumentParser(description="Проверка YOLO на фото или видео без подключения SO-101")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--confidence", type=float, default=0.60)
    parser.add_argument("--calibration", type=Path, help="Нарисовать треугольник захвата из TOML")
    args = parser.parse_args()
    if args.output.resolve() == args.source.resolve() or args.output.exists():
        parser.error("Укажите новый файл для результата")
    detector = YoloTeabag(args.weights, args.imgsz, args.confidence)
    config = None
    if args.calibration:
        from soarmhardathon.grasp_assist import GraspConfig

        config = GraspConfig.load(args.calibration)

    def annotate(bgr):
        detections = detector.detect(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if config is not None:
            config.check_image(bgr)
            triangle = np.rint(config.pixels).astype(np.int32)
            cv2.polylines(bgr, [triangle], True, (0, 255, 255), 2)
        for detection in detections:
            x1, y1, x2, y2 = map(round, detection.box)
            color = (0, 200, 0) if detection.label == "teabag" else (255, 100, 0)
            cv2.rectangle(bgr, (x1, y1), (x2, y2), color, 2)
            cv2.circle(bgr, tuple(np.rint(detection.center).astype(int)), 4, color, -1)
            text = f"{detection.label} {detection.confidence:.2f}"
            cv2.putText(bgr, text, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        return detections

    if args.source.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        try:
            image = cv2.imdecode(np.frombuffer(args.source.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        except OSError as exc:
            parser.error(str(exc))
        if image is None:
            parser.error(f"Не удалось прочитать изображение {args.source}")
        for detection in annotate(image):
            print(f"{detection.label}: {detection.confidence:.2f}, центр {detection.center.round(1)}")
        ok, encoded = cv2.imencode(args.output.suffix, image)
        if not ok:
            raise RuntimeError(f"Не удалось закодировать {args.output}")
        args.output.write_bytes(encoded.tobytes())
        return

    if args.output.suffix.lower() != ".mp4":
        parser.error("Для видео укажите выходной файл .mp4")
    capture = cv2.VideoCapture(str(args.source))
    writer = None
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        ok, frame = capture.read()
        if not ok or not np.isfinite(fps) or fps <= 0:
            parser.error(f"Не удалось прочитать видео {args.source}")
        height, width = frame.shape[:2]
        writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f"Не удалось открыть выходное видео {args.output}")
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
