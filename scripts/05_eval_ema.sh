#!/usr/bin/env bash
# Оценка политики с EMA-сглаживанием действий: то же, что 05_eval.sh,
# но выходы политики фильтруются (a = alpha*a_new + (1-alpha)*a_prev).
# EMA_ALPHA в configs/env.sh: меньше -> плавнее и медленнее реакция.
# Начните с 0.3; при дрожании руки снижайте (0.2, 0.1), при вялости — повышайте.
#
# Скорость руки (см. configs/env.sh):
# - EVAL_FPS выше 30 ускоряет исполнение действий пропорционально (36-45);
# - INFERENCE_TYPE=rtc убирает паузы инференса между чанками (только SmolVLA);
# - EMA_ALPHA ближе к 1.0 — меньше отставание сглаживания.
#   --dataset.repo_id="${HF_USER}/rollout_teabag_ema" \
  #  --dataset.num_episodes=10 \
  #  --dataset.fps="${EVAL_FPS:-${FPS}}" \
  #  --dataset.episode_time_s=20 \
  #  --dataset.reset_time_s="${RESET_TIME_S}" \
  #  --dataset.push_to_hub=false \
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh
scripts/apply_camera_settings.sh

uv run python -m soarmhardathon.yolo_stream eval_ema \
  --ema_alpha="${EMA_ALPHA:-0.3}" \
  --gripper_snap="${GRIPPER_SNAP:-35}" \
  --robot.type=so101_follower \
  --robot.port="${FOLLOWER_PORT}" \
  --robot.id="${FOLLOWER_ID}" \
  --robot.cameras="${CAMERAS}" \
  --policy.path="${POLICY_DIR}" \
  --strategy.type=base \
  --inference.type="${INFERENCE_TYPE:-sync}" \
  --fps="${EVAL_FPS:-${FPS}}" \
  --display_data=true
