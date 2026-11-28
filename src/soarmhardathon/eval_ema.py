"""Оценка политики на роботе с EMA-сглаживанием действий.

Тот же пайплайн, что у ``lerobot-rollout`` (стратегия episodic), но каждое
действие политики дополнительно проходит через EMA-фильтр::

    a_smooth[t] = alpha * a[t] + (1 - alpha) * a_smooth[t-1]

Фильтр сбрасывается вместе с инференс-движком в начале каждого эпизода.
Аргументы CLI — те же, что у ``lerobot-rollout``, плюс ``--ema_alpha=0.3``.
"""

import logging
import sys
import threading

import torch

from lerobot.cameras.opencv import OpenCVCameraConfig  # noqa: F401
from lerobot.configs import parser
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


def wrap_engine_with_ema(engine, alpha: float) -> None:
    """Пропускать действия инференс-движка через EMA-фильтр.

    Сброс движка (начало эпизода) сбрасывает и фильтр, чтобы состояние
    не перетекало между эпизодами.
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
        prediction = transition_to_prediction(transition)
        if prediction:
            return create_transition(action=smoothed, prediction=prediction)
        return smoothed

    def reset() -> None:
        ema.reset()
        orig_reset()

    engine.get_action = get_action
    engine.reset = reset


def _extract_ema_alpha(default: float = 0.3) -> float:
    """Достать --ema_alpha=... из argv, убрав его до парсера draccus."""
    alpha = default
    rest = [sys.argv[0]]
    for arg in sys.argv[1:]:
        if arg.startswith("--ema_alpha="):
            alpha = float(arg.split("=", 1)[1])
        else:
            rest.append(arg)
    sys.argv = rest
    return alpha


@parser.wrap()
def rollout(cfg: RolloutConfig, ema_alpha: float = 0.3) -> None:
    init_logging(console_level=cfg.inference.log_level)

    if cfg.display_data:
        init_visualization(cfg.display_mode, session_name="rollout", ip=cfg.display_ip, port=cfg.display_port)

    signal_handler = ProcessSignalHandler(use_threads=True, display_pid=False)
    shutdown_event = signal_handler.shutdown_event
    if not isinstance(shutdown_event, threading.Event):
        raise RuntimeError("ProcessSignalHandler(use_threads=True) must hand out a threading.Event")

    logger.info("Building rollout context...")
    ctx = build_rollout_context(cfg, shutdown_event)
    wrap_engine_with_ema(ctx.policy.inference, ema_alpha)
    logger.info("EMA filter enabled: alpha=%.3f", ema_alpha)

    strategy = create_strategy(cfg.strategy)
    try:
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
    rollout(ema_alpha=_extract_ema_alpha())


if __name__ == "__main__":
    main()
