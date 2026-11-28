#!/usr/bin/env bash
# Запись датасета. Только успешные эпизоды!
# Во время записи:
#   стрелка вправо — досрочно завершить эпизод (сохранить)
#   стрелка влево  — перезаписать текущий эпизод (если неудачный)
#   стрелка вниз   — досрочно закончить reset-фазу
# Дозапись в существующий датасет: --resume=true
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh

uv run lerobot-record \
  --robot.type=so101_follower \
  --robot.port="${FOLLOWER_PORT}" \
  --robot.id="${FOLLOWER_ID}" \
  --robot.cameras="${CAMERAS}" \
  --teleop.type=so101_leader \
  --teleop.port="${LEADER_PORT}" \
  --teleop.id="${LEADER_ID}" \
  --dataset.repo_id="${DATASET_REPO_ID}" \
  --dataset.single_task="${TASK}" \
  --dataset.num_episodes="${NUM_EPISODES}" \
  --dataset.fps="${FPS}" \
  --dataset.episode_time_s="${EPISODE_TIME_S}" \
  --dataset.reset_time_s="${RESET_TIME_S}" \
  --dataset.push_to_hub=true \
  --display_data=true \
  --resume=false
