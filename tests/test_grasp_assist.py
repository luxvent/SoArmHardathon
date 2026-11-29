from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from soarmhardathon.grasp_assist import ARM, GRIPPER, GraspAssist, GraspConfig, install_grasp_assist
from soarmhardathon.yolo_teabag import Detection


@pytest.fixture
def config():
    hover = np.array([[0, 0, 0, 0, 0], [4, 0, 0, 0, 0], [0, 4, 0, 0, 0]], dtype=float)
    return GraspConfig(
        camera="front", frame_size=(200, 150), pixels=np.array([[20, 20], [100, 20], [20, 100]]),
        hover=hover, pick=hover + [0, 0, 4, 0, 0], gripper_open=65, gripper_closed=0,
        trigger_gripper_min=35, entry_radius=5, arrival_tolerance=0.5, max_joint_travel=15,
        joint_speed=10, stable_frames=3, stable_px=4, close_seconds=0.25, timeout=4,
        weights=Path("unused.onnx"), imgsz=640, confidence=0.6,
    )


class Detector:
    def __init__(self):
        self.results = [Detection("teabag", 0.9, (30, 30, 50, 50))]

    def detect(self, _image):
        return self.results


def observation(arm=None, gripper=65):
    arm = [0] * len(ARM) if arm is None else arm
    return {**dict(zip(ARM, arm, strict=True)), GRIPPER: gripper, "front": np.zeros((150, 200, 3), dtype=np.uint8)}


def test_interpolates_poses_only_inside_calibration(config):
    config.validate()
    hover, pick = config.poses(np.array([40, 40]))
    np.testing.assert_allclose(hover, [1, 1, 0, 0, 0])
    np.testing.assert_allclose(pick, [1, 1, 4, 0, 0])
    assert config.poses(np.array([100, 100])) is None


def test_full_pickup_uses_bounded_steps_and_resumes_policy(config):
    aid = GraspAssist(config, Detector())
    obs = observation()
    policy_action = dict.fromkeys((*ARM, GRIPPER), 40)
    phases = []
    for tick in range(40):
        command = aid.step(policy_action, obs, tick / 10)
        phases.append(aid.phase)
        assert max(abs(command[key] - obs[key]) for key in ARM) <= 1.0 + 1e-8
        assert command[GRIPPER] == (0 if aid.phase in {"close", "lift", "done"} else 65)
        obs.update(command)
        if aid.phase == "done":
            break
    assert list(dict.fromkeys(phases)) == ["acquire", "hover", "descend", "close", "lift", "done"]
    assert aid.step(policy_action, obs, 4) is policy_action
    aid.reset()
    assert aid.phase == "idle"


def test_closed_gripper_and_remote_pose_do_not_trigger(config):
    aid = GraspAssist(config, Detector())
    policy_action = dict.fromkeys((*ARM, GRIPPER), 40)
    assert aid.step(policy_action, observation(gripper=0), 0) is policy_action
    assert aid.step(policy_action, observation(arm=[20] * len(ARM)), 1) is policy_action


def test_ambiguous_detection_clears_streak_and_times_out(config):
    detector = Detector()
    aid = GraspAssist(config, detector)
    obs = observation()
    policy_action = dict.fromkeys((*ARM, GRIPPER), 40)
    aid.step(policy_action, obs, 0)
    aid.step(policy_action, obs, 0.1)
    detector.results.append(Detection("teabag", 0.85, (40, 30, 60, 50)))
    result = aid.step(policy_action, obs, 0.2)
    assert result[GRIPPER] == 65
    assert all(result[key] == obs[key] for key in ARM)
    detector.results.pop()
    aid.step(policy_action, obs, 0.3)
    assert aid.phase == "acquire"
    with pytest.raises(RuntimeError, match="таймаут"):
        aid.step(policy_action, obs, 4.1)


def test_rollout_holds_policy_queue_and_records_assisted_action(config):
    calls = []
    engine = SimpleNamespace(get_action=lambda frame: calls.append(frame) or frame,
                             reset=lambda: calls.append("reset"))
    processors = SimpleNamespace(robot_action_processor=lambda step: step[0].copy())
    ctx = SimpleNamespace(policy=SimpleNamespace(inference=engine), processors=processors)
    aid = GraspAssist(config, Detector())
    install_grasp_assist(ctx, aid)
    assert engine.get_action("before") == "before"
    action = dict.fromkeys((*ARM, GRIPPER), 40)
    command = processors.robot_action_processor((action, observation()))
    assert action == command and action[GRIPPER] == 65
    assert engine.get_action("during") == "before"
    aid.phase = "done"
    assert engine.get_action("after") == "after"
    assert engine.get_action("next") == "next"
    assert calls == ["before", "reset", "after", "next"]
    engine.reset()
    assert aid.phase == "idle"
