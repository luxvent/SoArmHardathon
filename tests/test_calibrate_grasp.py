from pathlib import Path
import tomllib

import numpy as np
import pytest

from soarmhardathon.calibrate_grasp import build_calibration, render_toml
from soarmhardathon.grasp_assist import ARM, GRIPPER, GraspConfig
from soarmhardathon.yolo_teabag import Detection


GROUPS = [(0, 1, 2), (3, 4, 5), (6, 7, 8)]


class Recording:
    features = {"observation.images.front": {}, "observation.state": {"names": [GRIPPER, *reversed(ARM)]}}

    def __init__(self):
        self.states = []
        for episode in range(3):
            for pose in ([0, 1, 2, 3, 4], [0, 1, 2, 3, 4], [0, 1, 6, 3, 4]):
                self.states.append({"episode_index": episode, "observation.state": [65, *reversed(pose)]})

    def select_columns(self, columns):
        assert columns == ["observation.state", "episode_index"]
        return self.states

    def __getitem__(self, index):
        return {"observation.images.front": np.full((3, 120, 160), index, dtype=np.uint8)}


class Detector:
    def detect(self, image):
        assert image.shape == (120, 160, 3)
        x, y = {0: (30, 30), 3: (90, 30), 6: (30, 90)}[image[0, 0, 0]]
        return [Detection("teabag", 0.94, (x - 2, y - 2, x + 2, y + 2)),
                Detection("mug", 0.99, (18, 20, 50, 80))]


@pytest.fixture
def settings():
    template = Path(__file__).resolve().parents[1] / "configs" / "grasp_yolo.example.toml"
    return tomllib.loads(template.read_text(encoding="utf-8"))


def test_generates_toml_consumed_by_rollout(settings):
    values = build_calibration(Recording(), Detector(), GROUPS, settings)
    config = GraspConfig.from_values(tomllib.loads(render_toml(values, GROUPS)), Path("configs"))
    assert config.frame_size == (160, 120)
    np.testing.assert_array_equal(config.pixels, [[30, 30], [90, 30], [30, 90]])
    np.testing.assert_array_equal(config.hover[0], [0, 1, 2, 3, 4])
    np.testing.assert_array_equal(config.pick[0], [0, 1, 6, 3, 4])


def test_rejects_ambiguous_detection(settings):
    class AmbiguousDetector(Detector):
        def detect(self, image):
            return super().detect(image) + [Detection("teabag", 0.8, (90, 90, 99, 99))]

    with pytest.raises(ValueError, match="ровно один"):
        build_calibration(Recording(), AmbiguousDetector(), GROUPS, settings)


def test_rejects_frames_from_different_episodes(settings):
    with pytest.raises(ValueError, match="из одного эпизода"):
        build_calibration(Recording(), Detector(), [(0, 1, 4), *GROUPS[1:]], settings)
