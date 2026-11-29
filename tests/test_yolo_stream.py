import numpy as np

from soarmhardathon.yolo_stream import _annotate_observation


class _FakeWorker:
    conf = 0.015

    def submit(self, frames):
        assert len(frames) == 1
        assert next(iter(frames)) in {"front", "observation.images.front"}
        detections = [("tea bag", 0.9, (2, 2, 8, 8))]
        return {key: detections for key in frames}


def test_overlay_is_added_only_to_front_without_mutating_observations():
    front = np.zeros((12, 16, 3), dtype=np.uint8)
    wrist = np.zeros((3, 12, 16), dtype=np.uint8)
    observations = {
        "observation.images.front": front,
        "observation.images.wrist": wrist,
    }

    displayed = _annotate_observation(observations, _FakeWorker())

    assert displayed is not observations
    assert displayed["observation.images.front"].shape == front.shape
    assert displayed["observation.images.wrist"].shape == wrist.shape
    assert not np.array_equal(displayed["observation.images.front"], front)
    np.testing.assert_array_equal(displayed["observation.images.wrist"], wrist)
    assert np.count_nonzero(front) == 0
    assert np.count_nonzero(wrist) == 0


def test_overlay_supports_short_front_camera_key():
    front = np.zeros((12, 16, 3), dtype=np.uint8)
    wrist = np.zeros((12, 16, 3), dtype=np.uint8)
    observations = {"front": front, "wrist": wrist}

    displayed = _annotate_observation(observations, _FakeWorker())

    assert not np.array_equal(displayed["front"], front)
    np.testing.assert_array_equal(displayed["wrist"], wrist)
