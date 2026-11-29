"""Live camera view using the custom Label Studio ``best.pt`` detector."""

import argparse
import logging
import time

import cv2
import numpy as np

from soarmhardathon.yolo_teabag import CLASS_COLORS, YoloTeabag

logger = logging.getLogger(__name__)

def detect(frame: np.ndarray, model, conf: float, imgsz: int, device: str | None):
    """Return overlay tuples, preserving the shared detector's canonical labels."""
    if isinstance(model, YoloTeabag):
        return [
            (detection.label, detection.confidence, tuple(map(round, detection.box)))
            for detection in model.detect_bgr(frame)
        ]
    raise TypeError("Expected a YoloTeabag detector loaded from a trained .pt checkpoint")


def annotate(frame: np.ndarray, detections, conf: float) -> np.ndarray:
    out = frame.copy()
    for label, score, (x1, y1, x2, y2) in detections:
        if score < conf:
            continue
        x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
        color = CLASS_COLORS.get(label, (255, 255, 255))
        text = f"{label} {score:.2f}"
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(out, (x1, max(0, y1 - th - 8)), (x1 + tw + 4, y1), color, -1)
        cv2.putText(
            out, text, (x1 + 2, max(th + 2, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--camera",
        default="/dev/video4",
        help="устройство камеры, например /dev/video4 или индекс 4 (front по умолчанию)",
    )
    parser.add_argument("--model", default="weights/teabag/best.pt", help="веса обученного YOLO .pt")
    parser.add_argument("--conf", type=float, default=0.55, help="порог уверенности")
    parser.add_argument("--imgsz", type=int, default=640, help="размер изображения для YOLO")
    parser.add_argument("--device", default=None, help="cuda/cpu (по умолчанию — авто)")
    parser.add_argument("--frames", type=int, default=0, help="ограничить число кадров (0 = бесконечно)")
    parser.add_argument("--save", default=None, help="сохранить последний кадр в файл, без окна")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    model = YoloTeabag(args.model, args.imgsz, args.conf, args.device)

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
        if not cv2.imwrite(args.save, last):
            raise RuntimeError(f"Не удалось сохранить кадр {args.save}")
        logger.info("кадр сохранён: %s", args.save)


if __name__ == "__main__":
    main()
