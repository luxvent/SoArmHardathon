"""Оценка политики на роботе с EMA-сглаживанием действий.

Тот же пайплайн, что у ``lerobot-rollout`` (стратегия episodic), но каждое
действие политики дополнительно проходит через EMA-фильтр::

    a_smooth[t] = alpha * a[t] + (1 - alpha) * a_smooth[t-1]

Фильтр сбрасывается вместе с инференс-движком в начале каждого эпизода.

Дополнительно есть "дожим" клешни (``--gripper_snap``): если политика просит
закрыть захват сильнее порога (по датасету клешня: 0 = закрыта, ~71 = открыта),
значение принудительно заменяется на полное закрытие. Позволяет не ронять
объект, если политика "недожимает" клешню, — без переобучения.

Аргументы CLI — те же, что у ``lerobot-rollout``, плюс ``--ema_alpha=0.3``,
``--gripper_snap=35`` (порог; 0 или отсутствие аргумента — выключено).
"""

import logging
from pathlib import Path
import sys
import threading

import torch

from lerobot.cameras.opencv import OpenCVCameraConfig  # noqa: F401
from lerobot.configs import parser
from lerobot.inference import SyncInferenceConfig
from lerobot.processor import (
    create_transition,
    policy_output_to_transition,
    transition_to_policy_action,
    transition_to_prediction,
)
from lerobot.robots import so_follower  # noqa: F401
from lerobot.rollout import RolloutConfig, build_rollout_context, create_strategy
from lerobot.teleoperators import so_leader  # noqa: F401
from lerobot.utils import init_logging, register_third_party_plugins
from lerobot.utils.process import ProcessSignalHandler
from lerobot.utils.visualization_utils import init_visualization, shutdown_visualization

from soarmhardathon.ema_filter import EMAFilter

logger = logging.getLogger(__name__)


def wrap_engine_with_ema(
    engine,
    alpha: float,
    gripper_snap: float | None = None,
    gripper_index: int = -1,
    gripper_close: float = 0.0,
) -> None:
    """Пропускать действия инференс-движка через EMA-фильтр и дожим клешни.

    Сброс движка (начало эпизода) сбрасывает и фильтр, чтобы состояние
    не перетекало между эпизодами. Если задан gripper_snap, действия клешни
    меньше порога заменяются на gripper_close (полное закрытие) уже после EMA.
    """
    ema = EMAFilter(alpha)
    orig_get_action = engine.get_action
    orig_reset = engine.reset

    def get_action(obs_frame):
        out = orig_get_action(obs_frame)
        if out is None:
            return None
        transition = policy_output_to_transition(out)
        action = transition_to_policy_action(transition)
        smoothed = torch.as_tensor(ema.update(action.numpy()), dtype=action.dtype)
        if gripper_snap is not None and smoothed[..., gripper_index] < gripper_snap:
            smoothed = smoothed.clone()
            smoothed[..., gripper_index] = gripper_close
        prediction = transition_to_prediction(transition)
        if prediction:
            return create_transition(action=smoothed, prediction=prediction)
        return smoothed

    def reset() -> None:
        ema.reset()
        orig_reset()

    engine.get_action = get_action
    engine.reset = reset


def _pop_cli_float(name: str, default: float | None) -> float | None:
    value = _pop_cli_option(name)
    return float(value) if value is not None else default


def _pop_cli_option(name: str) -> str | None:
    """Достать --<name>=... из argv, убрав его до парсера draccus."""
    value = None
    rest = [sys.argv[0]]
    prefix = f"--{name}="
    for arg in sys.argv[1:]:
        if arg.startswith(prefix):
            value = arg[len(prefix):]
        else:
            rest.append(arg)
    sys.argv = rest
    return value


@parser.wrap()
def rollout(
    cfg: RolloutConfig,
    ema_alpha: float = 0.3,
    gripper_snap: float | None = None,
    gripper_index: int = -1,
    gripper_close: float = 0.0,
    grasp_config: Path | None = None,
) -> None:
    init_logging(console_level=cfg.inference.log_level)

    assist = None
    if grasp_config is not None:
        from soarmhardathon.grasp_assist import GraspAssist, GraspConfig, install_grasp_assist
        from soarmhardathon.yolo_teabag import YoloTeabag

        if (
            cfg.robot is None
            or cfg.robot.type != "so101_follower"
            or not cfg.robot.use_degrees
            or not isinstance(cfg.inference, SyncInferenceConfig)
            or cfg.strategy.type != "episodic"
            or cfg.teleop is not None
            or cfg.interpolation_multiplier != 1
        ):
            raise ValueError("YOLO grasp requires SO-101 in degrees, sync, episodic, no teleop and interpolation=1")
        if cfg.strategy.reset_to_initial_position or cfg.return_to_initial_position:
            raise ValueError("YOLO grasp requires disabling automatic return at episode reset and shutdown")
        calibration = GraspConfig.load(grasp_config)
        camera = cfg.robot.cameras.get(calibration.camera)
        if camera is None or (camera.width, camera.height) != calibration.frame_size:
            raise ValueError("Камера и её разрешение должны совпадать с калибровкой YOLO grasp")
        detector = YoloTeabag(calibration.weights, calibration.imgsz, calibration.confidence)
        assist = GraspAssist(calibration, detector)

    if cfg.display_data:
        init_visualization(cfg.display_mode, session_name="rollout", ip=cfg.display_ip, port=cfg.display_port)

    signal_handler = ProcessSignalHandler(use_threads=True, display_pid=False)
    shutdown_event = signal_handler.shutdown_event
    if not isinstance(shutdown_event, threading.Event):
        raise RuntimeError("ProcessSignalHandler(use_threads=True) must hand out a threading.Event")

    logger.info("Building rollout context...")
    ctx = build_rollout_context(cfg, shutdown_event)
    wrap_engine_with_ema(ctx.policy.inference, ema_alpha, gripper_snap, gripper_index, gripper_close)
    logger.info("EMA filter enabled: alpha=%.3f", ema_alpha)
    if gripper_snap:
        logger.info(
            "Gripper snap enabled: значения < %.1f -> %.1f (индекс %d)", gripper_snap, gripper_close, gripper_index
        )

    strategy = create_strategy(cfg.strategy)
    try:
        if assist is not None:
            install_grasp_assist(ctx, assist)
        strategy.setup(ctx)
        strategy.run(ctx)
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    finally:
        strategy.teardown(ctx)
        if cfg.display_data:
            shutdown_visualization(cfg.display_mode)

    if ctx.policy.inference.failed:
        logger.error("Rollout ended by a terminal fault: %s", ctx.policy.inference.failure_traceback)
        raise SystemExit(1)
    logger.info("Rollout finished")


def main() -> None:
    register_third_party_plugins()
    ema_alpha = _pop_cli_float("ema_alpha", 0.3)
    gripper_snap = _pop_cli_float("gripper_snap", None)
    grasp_config = _pop_cli_option("grasp_config")
    if gripper_snap is not None and gripper_snap <= 0:
        gripper_snap = None
    rollout(
        ema_alpha=ema_alpha if ema_alpha is not None else 0.3,
        gripper_snap=gripper_snap,
        gripper_index=int(_pop_cli_float("gripper_index", -1) or -1),
        gripper_close=_pop_cli_float("gripper_close", 0.0) or 0.0,
        grasp_config=Path(grasp_config) if grasp_config is not None else None,
    )


if __name__ == "__main__":
    main()
