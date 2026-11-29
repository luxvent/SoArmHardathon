"""Живой вид с камеры с детекцией YOLO-World: кружка и белый пакетик.

YOLO-World — open-vocabulary детектор: классы задаются текстом.
Для пакетика используется описание ``small white paper pouch``. Кадр
сканируется перекрывающимися фрагментами, чтобы небольшой пакетик занимал
больше места на входе модели.
Модель загружается из ``yolov8s-worldv2.pt`` в корне проекта.

По умолчанию используется front-камера ``/dev/video4``. Запуск:
``scripts/08_yolo_view.sh`` или

    uv run python -m soarmhardathon.yolo_view [--camera /dev/video4] [--conf 0.015]

Во время eval/записи камера занята тем процессом — просмотрщик запускайте
отдельно от них. Клавиша q — выход. Для headless-проверки:
--frames N --save путь.jpg (обработать N кадров, сохранить последний, без окна).
"""

import argparse
import logging
import time

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# DEFAULT_CLASSES = ["mug", "small gray paper pouch"]
# DISPLAY_NAMES = {"mug": "mug", "small gray paper pouch": "tea bag"}
DEFAULT_CLASSES = ["mug", "small gray paper pouch"]
DISPLAY_NAMES = {"mug": "mug", "small gray paper pouch": "tea bag"}
COLORS = [(80, 220, 60), (60, 160, 255)]  # BGR на класс


def detect(frame: np.ndarray, model, conf: float, imgsz: int, device: str | None):
    height, width = frame.shape[:2]
    tile_width = max(1, round(width * 0.6))
    tile_height = max(1, round(height * 0.6))
    offsets = [
        (0, 0),
        (width - tile_width, 0),
        (0, height - tile_height),
        (width - tile_width, height - tile_height),
    ]
    tiles = [frame[y : y + tile_height, x : x + tile_width] for x, y in offsets]
    results = model.predict(
        [frame, *tiles],
        conf=conf,
        imgsz=imgsz,
        verbose=False,
        device=device,
    )
    names = results[0].names
    detections = []

    for box in results[0].boxes:
        cls_id = int(box.cls)
        if cls_id == 0 and float(box.conf) >= max(conf, 0.15):
            detections.append(
                (
                    DISPLAY_NAMES.get(names[cls_id], names[cls_id]),
                    float(box.conf),
                    tuple(int(value) for value in box.xyxy[0]),
                )
            )

    for result, (offset_x, offset_y) in zip(results[1:], offsets, strict=True):
        for box in result.boxes:
            cls_id = int(box.cls)
            if cls_id != 1:
                continue
            x1, y1, x2, y2 = (int(value) for value in box.xyxy[0])
            detections.append(
                (
                    DISPLAY_NAMES.get(names[cls_id], names[cls_id]),
                    float(box.conf),
                    (
                        max(0, x1 + offset_x),
                        max(0, y1 + offset_y),
                        min(width, x2 + offset_x),
                        min(height, y2 + offset_y),
                    ),
                )
            )

    # Overlapping tiles may report the same bag; keep its strongest box.
    detections.sort(key=lambda detection: detection[1], reverse=True)
    unique_detections = []
    for detection in detections:
        label, _, (x1, y1, x2, y2) = detection
        area = max(0, x2 - x1) * max(0, y2 - y1)
        duplicate = False
        for kept_label, _, (kx1, ky1, kx2, ky2) in unique_detections:
            if label != kept_label:
                continue
            intersection = max(0, min(x2, kx2) - max(x1, kx1)) * max(
                0, min(y2, ky2) - max(y1, ky1)
            )
            kept_area = max(0, kx2 - kx1) * max(0, ky2 - ky1)
            union = area + kept_area - intersection
            if union and intersection / union > 0.5:
                duplicate = True
                break
        if not duplicate:
            unique_detections.append(detection)
    return unique_detections


def annotate(frame: np.ndarray, detections, conf: float) -> np.ndarray:
    out = frame.copy()
    for label, score, (x1, y1, x2, y2) in detections:
        if score < conf:
            continue
        color = COLORS[0] if label == "mug" else COLORS[1]
        label = f"{label} {score:.2f}"
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(out, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(out, label, (x1 + 2, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--camera",
        default="/dev/video4",
        help="устройство камеры, например /dev/video4 или индекс 4 (front по умолчанию)",
    )
    parser.add_argument("--model", default="yolov8s-worldv2.pt", help="веса YOLO-World")
    parser.add_argument("--classes", default=",".join(DEFAULT_CLASSES), help="классы через запятую")
    parser.add_argument("--conf", type=float, default=0.015, help="порог уверенности")
    parser.add_argument("--imgsz", type=int, default=640, help="размер изображения для YOLO")
    parser.add_argument("--device", default=None, help="cuda/cpu (по умолчанию — авто)")
    parser.add_argument("--frames", type=int, default=0, help="ограничить число кадров (0 = бесконечно)")
    parser.add_argument("--save", default=None, help="сохранить последний кадр в файл, без окна")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    from ultralytics import YOLO

    model = YOLO(args.model)
    classes = [c.strip() for c in args.classes.split(",") if c.strip()]
    model.set_classes(classes)
    logger.info("YOLO-World: описания классов %s", classes)

    device = args.camera.removeprefix("/dev/video")
    if not device.isdecimal():
        raise SystemExit(f"Ожидался индекс камеры или /dev/videoN, получено: {args.camera}")
    camera = int(device)
    cap = cv2.VideoCapture(camera, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise SystemExit(f"Камера {args.camera} недоступна (занята eval/записью?)")

    shown = 0
    last = None
    failed_reads = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                failed_reads += 1
                if failed_reads >= 30:
                    raise RuntimeError(f"Не удалось получить кадр с камеры {args.camera}")
                time.sleep(0.01)
                continue
            failed_reads = 0
            detections = detect(frame, model, args.conf, args.imgsz, args.device)
            annotated = annotate(frame, detections, args.conf)
            shown += 1
            if args.save:
                last = annotated
            else:
                cv2.imshow("YOLO: mug / tea bag", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if args.frames and shown >= args.frames:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    if args.save and last is not None:
        cv2.imwrite(args.save, last)
        logger.info("кадр сохранён: %s", args.save)


if __name__ == "__main__":
    main()
