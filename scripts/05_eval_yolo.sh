#!/usr/bin/env bash
# Один оценочный эпизод SmolVLA с доводкой захвата.
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh

grasp_config="${1:-configs/grasp_yolo.toml}"
if [[ ! -f "$grasp_config" ]]; then
  printf 'Файл калибровки не найден: %s\n' "$grasp_config" >&2
  exit 1
fi

uv run python -m soarmhardathon.eval_ema \
  --grasp_config="$grasp_config" \
  --ema_alpha="${EMA_ALPHA:-0.3}" \
  --robot.type=so101_follower \
  --robot.port="${FOLLOWER_PORT}" \
  --robot.id="${FOLLOWER_ID}" \
  --robot.cameras="${CAMERAS}" \
  --robot.use_degrees=true \
  --robot.max_relative_target='{shoulder_pan: 5, shoulder_lift: 5, elbow_flex: 5, wrist_flex: 5, wrist_roll: 5, gripper: 100}' \
  --policy.path="${POLICY_DIR}" \
  --inference.type=sync \
  --strategy.type=episodic \
  --strategy.reset_to_initial_position=false \
  --return_to_initial_position=false \
  --task="${TASK}" \
  --fps="${FPS}" \
  --dataset.repo_id="${HF_USER}/rollout_teabag_yolo_$(date +%Y%m%d_%H%M%S)" \
  --dataset.num_episodes=1 \
  --dataset.fps="${FPS}" \
  --dataset.episode_time_s=40 \
  --dataset.reset_time_s="${RESET_TIME_S}" \
  --dataset.push_to_hub=false \
  --display_data=true
