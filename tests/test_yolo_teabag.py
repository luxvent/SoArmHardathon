from types import SimpleNamespace

import numpy as np

from soarmhardathon.yolo_teabag import (
    CLASS_COLORS,
    YoloTeabag,
    canonical_label,
    class_label_map,
)


class _Scalar:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


def _box(class_id, confidence, coords):
    return SimpleNamespace(
        cls=_Scalar(class_id),
        conf=_Scalar(confidence),
        xyxy=np.asarray([coords]),
    )


def test_custom_checkpoint_names_are_normalized_semantically():
    assert canonical_label("Tea_bag") == "teabag"
    assert canonical_label("Mug") == "mug"
    assert canonical_label("unrelated") is None
    assert class_label_map({0: "Mug", 1: "Tea_bag"}) == {0: "mug", 1: "teabag"}


def test_class_colors_match_training_labels():
    assert CLASS_COLORS == {"teabag": (0, 100, 0), "mug": (100, 0, 0)}


def test_model_predictions_use_class_mapping_and_crop_offsets(tmp_path, monkeypatch):
    weights = tmp_path / "best.pt"
    weights.touch()
    tile_results = [
        SimpleNamespace(boxes=[_box(1, 0.9, [10, 20, 30, 40])]),
        SimpleNamespace(boxes=[]),
        SimpleNamespace(boxes=[]),
        SimpleNamespace(boxes=[_box(0, 0.7, [5, 6, 25, 26])]),
    ]

    class FakeYOLO:
        names = {0: "Mug", 1: "Tea_bag"}

        def __init__(self, _weights):
            pass

        def predict(self, **kwargs):
            assert len(kwargs["source"]) == 4
            return tile_results

    monkeypatch.setitem(
        __import__("sys").modules,
        "ultralytics",
        SimpleNamespace(YOLO=FakeYOLO),
    )
    detector = YoloTeabag(weights)

    detections = detector.detect_bgr(np.zeros((80, 100, 3), dtype=np.uint8))

    assert [(d.label, d.confidence) for d in detections] == [("teabag", 0.9), ("mug", 0.7)]
    assert detections[0].box == (10.0, 20.0, 30.0, 40.0)
    assert detections[1].box == (45.0, 38.0, 65.0, 58.0)


def test_overlapping_cross_class_boxes_keep_teabag_even_at_lower_confidence(
    tmp_path, monkeypatch
):
    weights = tmp_path / "best.pt"
    weights.touch()
    tile_results = [
        SimpleNamespace(
            boxes=[
                _box(0, 0.95, [10, 10, 40, 40]),
                _box(1, 0.60, [11, 11, 41, 41]),
            ]
        ),
        SimpleNamespace(boxes=[]),
        SimpleNamespace(boxes=[]),
        SimpleNamespace(boxes=[]),
    ]

    class FakeYOLO:
        names = {0: "Mug", 1: "Tea_bag"}

        def __init__(self, _weights):
            pass

        def predict(self, **kwargs):
            return tile_results

    monkeypatch.setitem(
        __import__("sys").modules,
        "ultralytics",
        SimpleNamespace(YOLO=FakeYOLO),
    )
    detector = YoloTeabag(weights)

    detections = detector.detect_bgr(np.zeros((80, 100, 3), dtype=np.uint8))

    assert len(detections) == 1
    assert detections[0].label == "teabag"
    assert detections[0].confidence == 0.60
