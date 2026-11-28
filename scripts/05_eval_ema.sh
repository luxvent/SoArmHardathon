#!/usr/bin/env bash
# Оценка политики с EMA-сглаживанием действий: то же, что 05_eval.sh,
# но выходы политики фильтруются (a = alpha*a_new + (1-alpha)*a_prev).
# EMA_ALPHA в configs/env.sh: меньше -> плавнее и медленнее реакция.
# Начните с 0.3; при дрожании руки снижайте (0.2, 0.1), при вялости — повышайте.
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh

uv run python -m soarmhardathon.eval_ema \
  --ema_alpha="${EMA_ALPHA:-0.3}" \
  --gripper_snap="${GRIPPER_SNAP:-35}" \
  --robot.type=so101_follower \
  --robot.port="${FOLLOWER_PORT}" \
  --robot.id="${FOLLOWER_ID}" \
  --robot.cameras="${CAMERAS}" \
  --policy.path="${POLICY_DIR}" \
  --strategy.type=episodic \
  --dataset.repo_id="${HF_USER}/rollout_teabag_ema" \
  --dataset.num_episodes=3 \
  --dataset.fps="${FPS}" \
  --dataset.episode_time_s=40 \
  --dataset.reset_time_s="${RESET_TIME_S}" \
  --dataset.push_to_hub=false \
  --display_data=true

