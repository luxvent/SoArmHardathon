#!/usr/bin/env bash
# Запись датасета. Только успешные эпизоды!
# Во время записи:
#   стрелка вправо — досрочно завершить эпизод (сохранить)
#   стрелка влево  — перезаписать текущий эпизод (если неудачный)
#   стрелка вниз   — досрочно закончить reset-фазу
# Дозапись в существующий датасет: RESUME=true ./scripts/03_record.sh
# (repo_id и путь к датасету берутся из DATASET_RESUME_REPO_ID / DATASET_ROOT в configs/env.sh)
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh
scripts/apply_camera_settings.sh

if [[ "${RESUME:-false}" == "true" ]]; then
  REPO_ID="${DATASET_RESUME_REPO_ID}"
  RESUME_ARGS=(--resume=true --dataset.root="${DATASET_ROOT}")
else
  REPO_ID="${DATASET_REPO_ID}"
  RESUME_ARGS=(--resume=false)
fi

uv run python -m soarmhardathon.yolo_stream record \
  --robot.type=so101_follower \
  --robot.port="${FOLLOWER_PORT}" \
  --robot.id="${FOLLOWER_ID}" \
  --robot.cameras="${CAMERAS}" \
  --teleop.type=so101_leader \
  --teleop.port="${LEADER_PORT}" \
  --teleop.id="${LEADER_ID}" \
  --dataset.repo_id="${REPO_ID}" \
  --dataset.single_task="${TASK}" \
  --dataset.num_episodes="${NUM_EPISODES}" \
  --dataset.fps="${FPS}" \
  --dataset.episode_time_s="${EPISODE_TIME_S}" \
  --dataset.reset_time_s="${RESET_TIME_S}" \
  --dataset.push_to_hub=true \
  --display_data=true \
"${RESUME_ARGS[@]}" \
  --play_sounds=true
