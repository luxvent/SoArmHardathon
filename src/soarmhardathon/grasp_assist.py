"""Local, taught pickup for SO-101, using the fixed camera's pixel coordinates."""

from collections import deque
from dataclasses import dataclass
import logging
from pathlib import Path
import time
import tomllib

import numpy as np


ARM = tuple(f"{name}.pos" for name in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"))
GRIPPER = "gripper.pos"
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GraspConfig:
    camera: str
    frame_size: tuple[int, int]
    pixels: np.ndarray
    hover: np.ndarray
    pick: np.ndarray
    gripper_open: float
    gripper_closed: float
    trigger_gripper_min: float
    entry_radius: float
    arrival_tolerance: float
    max_joint_travel: float
    joint_speed: float
    stable_frames: int
    stable_px: float
    close_seconds: float
    timeout: float
    weights: Path
    imgsz: int
    confidence: float

    @classmethod
    def load(cls, path: Path) -> "GraspConfig":
        with path.open("rb") as file:
            return cls.from_values(tomllib.load(file), path.parent)

    @classmethod
    def from_values(cls, values: dict, base_dir: Path) -> "GraspConfig":
        values = values.copy()
        samples = values.pop("samples", ())
        values["weights"] = base_dir / values["weights"]
        values["frame_size"] = tuple(values["frame_size"])
        for key in ("pixels", "hover", "pick"):
            values[key] = np.array([sample[key] for sample in samples], dtype=float)
        config = cls(**values)
        config.validate()
        return config

    def validate(self) -> None:
        if len(self.frame_size) != 2 or any(type(n) is not int or n <= 0 for n in self.frame_size):
            raise ValueError("frame_size должен содержать ширину и высоту кадра")
        for array, shape in ((self.pixels, (3, 2)), (self.hover, (3, 5)), (self.pick, (3, 5))):
            if array.shape != shape or not np.isfinite(array).all():
                raise ValueError("Укажите три пробы с двумя пиксельными координатами и пятью позициями на позу")
        matrix = (self.pixels[1:] - self.pixels[0]).T
        singular = np.linalg.svd(matrix, compute_uv=False)
        if singular[1] < 8 or singular[0] / singular[1] > 12:
            raise ValueError("Точки должны образовывать треугольник достаточной ширины в обеих осях")
        if (self.pixels < 0).any() or (self.pixels >= self.frame_size).any():
            raise ValueError("Калибровочные точки должны лежать внутри кадра")
        if any((np.abs(pose) > 180).any() for pose in (self.hover, self.pick)):
            raise ValueError("Позиции суставов SO-101 должны быть в градусах, в пределах [-180, 180]")
        if np.any(np.max(np.abs(self.hover - self.pick), axis=1) <= 2 * self.arrival_tolerance):
            raise ValueError("Позы hover и pick должны отличаться больше допуска прибытия")
        if not 0 <= self.gripper_closed < self.trigger_gripper_min <= self.gripper_open <= 100:
            raise ValueError("Ожидается gripper_closed < trigger_gripper_min <= gripper_open в [0, 100]")
        positive = (self.entry_radius, self.arrival_tolerance, self.max_joint_travel, self.joint_speed,
                    self.stable_px, self.close_seconds, self.timeout)
        if not all(np.isfinite(value) and value > 0 for value in positive):
            raise ValueError("Допуски, скорость и время должны быть конечными и положительными")
        if not self.arrival_tolerance < self.entry_radius < self.max_joint_travel <= 30:
            raise ValueError("Ожидается arrival_tolerance < entry_radius < max_joint_travel <= 30")
        if self.joint_speed > 25 or self.close_seconds >= self.timeout:
            raise ValueError("Ожидается joint_speed <= 25 и close_seconds < timeout")
        if type(self.stable_frames) is not int or self.stable_frames < 2:
            raise ValueError("stable_frames должен быть целым числом >= 2")

    def check_image(self, image) -> None:
        if not isinstance(image, np.ndarray) or image.shape != (*self.frame_size[::-1], 3):
            raise ValueError(f"Камера {self.camera!r} должна давать кадр {self.frame_size} (W, H)")

    def poses(self, pixel: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        uv = np.linalg.solve((self.pixels[1:] - self.pixels[0]).T, pixel - self.pixels[0])
        weights = np.array([1 - uv.sum(), *uv])
        if (weights < -1e-6).any():
            return None
        return weights @ self.hover, weights @ self.pick


class GraspAssist:
    def __init__(self, config: GraspConfig, detector):
        self.config = config
        self.detector = detector
        self.recent = deque(maxlen=config.stable_frames)
        self.reset()

    def reset(self) -> None:
        self.phase = "idle"
        self.recent.clear()

    def step(self, action: dict, obs: dict, now: float) -> dict:
        if self.phase == "done":
            return action
        cfg = self.config
        current = np.array([obs[key] for key in ARM], dtype=float)
        gripper = float(obs[GRIPPER])
        if not np.isfinite(current).all() or not 0 <= gripper <= 100:
            raise RuntimeError("Некорректные показания суставов SO-101")

        if self.phase == "idle":
            near_hover = np.max(np.abs(cfg.hover - current), axis=1).min() <= cfg.entry_radius
            if not near_hover or gripper < cfg.trigger_gripper_min:
                return action
            self.entry = current.copy()
            self.started = self.last_tick = now
            self.phase = "acquire"
            logger.info("YOLO grasp: поиск пакетика в зоне захвата")

        if now - self.started > cfg.timeout:
            raise RuntimeError(f"YOLO grasp: истёк таймаут на этапе {self.phase}")
        if np.max(np.abs(current - self.entry)) > cfg.max_joint_travel + cfg.arrival_tolerance:
            raise RuntimeError("YOLO grasp: рука вышла за допустимое отклонение от входной позы")
        dt = min(max(now - self.last_tick, 0), 0.10)
        self.last_tick = now

        if self.phase == "acquire":
            image = obs.get(cfg.camera)
            cfg.check_image(image)
            bags = [d for d in self.detector.detect(image) if d.label == "teabag" and cfg.poses(d.center) is not None]
            if len(bags) != 1:
                self.recent.clear()
            else:
                center = bags[0].center
                if any(np.linalg.norm(center - pixel) > cfg.stable_px for pixel in self.recent):
                    self.recent.clear()
                self.recent.append(center)
            if len(self.recent) == cfg.stable_frames:
                pixel = np.mean(self.recent, axis=0)
                poses = cfg.poses(pixel)
                if poses is None:
                    raise RuntimeError("YOLO grasp: цель вышла из калиброванной зоны")
                self.hover, self.pick = poses
                if np.max(np.abs(np.stack((self.hover, self.pick)) - self.entry)) > cfg.max_joint_travel:
                    raise RuntimeError("YOLO grasp: позы подхвата превышают max_joint_travel")
                self.phase = "hover"
                logger.info("YOLO grasp: устойчивый центр пакетика (%.1f, %.1f)", *pixel)
            return self.command(action, current, self.entry, cfg.gripper_open, dt)

        target = self.pick if self.phase in ("descend", "close") else self.hover
        reached = np.max(np.abs(target - current)) <= cfg.arrival_tolerance
        if self.phase == "hover" and reached:
            self.phase = "descend"
        elif self.phase == "descend" and reached:
            self.phase = "close"
            self.close_started = now
        elif self.phase == "close" and now - self.close_started >= cfg.close_seconds:
            if not reached:
                raise RuntimeError("YOLO grasp: рука сместилась во время закрытия захвата")
            self.phase = "lift"
        elif self.phase == "lift" and reached:
            self.phase = "done"
            logger.info("YOLO grasp: подъём завершён, управление возвращается к SmolVLA")

        closed = self.phase in ("close", "lift", "done")
        return self.command(action, current, target, cfg.gripper_closed if closed else cfg.gripper_open, dt)

    def command(self, action: dict, current: np.ndarray, target: np.ndarray, gripper: float, dt: float) -> dict:
        bound = self.config.joint_speed * dt
        delta = target - current
        # Keep the joint-space line segment when limiting the speed.
        largest = np.max(np.abs(delta))
        if largest > bound:
            delta *= bound / largest
        return {**action, **dict(zip(ARM, (current + delta).tolist(), strict=True)), GRIPPER: gripper}


def install_grasp_assist(ctx, assist) -> None:
    engine = ctx.policy.inference
    get_policy_action = engine.get_action
    reset_policy = engine.reset
    original_processor = ctx.processors.robot_action_processor
    cached_action = None

    def get_action(obs_frame):
        nonlocal cached_action
        if assist.phase not in ("idle", "done"):
            return cached_action
        if assist.phase == "done" and cached_action is not None:
            # Discard the pre-grasp SmolVLA chunk and the EMA history exactly once.
            cached_action = None
            reset_policy()
        result = get_policy_action(obs_frame)
        if assist.phase == "idle":
            cached_action = result
        return result

    def reset():
        nonlocal cached_action
        cached_action = None
        assist.reset()
        reset_policy()

    def process_action(step):
        action, obs = step
        processed = original_processor(step)
        command = assist.step(processed, obs, time.monotonic())
        if command is not processed:
            # The episodic strategy records this dictionary after dispatch.
            action.update(command)
        return command

    engine.get_action = get_action
    engine.reset = reset
    ctx.processors.robot_action_processor = process_action
