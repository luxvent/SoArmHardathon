#!/usr/bin/env bash
# Оценка политики на роботе: 10 автономных эпизодов с записью видео.
# Критерий успеха: пакетик целиком в кружке, рука отведена.
# Прогоните 2-3 чекпоинта (POLICY_DIR в configs/env.sh), считайте долю успехов.
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh

# Лидер не подключается: после каждого эпизода follower сам возвращается в
# позицию, зафиксированную при запуске скрипта (strategy.reset_to_initial_position=true,
# включено по умолчанию). Поэтому ПЕРЕД запуском поставьте руку в стартовую позу.
uv run lerobot-rollout \
  --robot.type=so101_follower \
  --robot.port="${FOLLOWER_PORT}" \
  --robot.id="${FOLLOWER_ID}" \
  --robot.cameras="${CAMERAS}" \
  --policy.path="${POLICY_DIR}" \
  --strategy.type=episodic \
  --dataset.repo_id="${HF_USER}/rollout_teabag" \
  --dataset.num_episodes=4 \
  --dataset.fps="${FPS}" \
  --dataset.episode_time_s=40 \
  --dataset.reset_time_s="${RESET_TIME_S}" \
  --dataset.push_to_hub=false \
  --display_data=true
