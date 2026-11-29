#!/usr/bin/env bash
# Оценка X-VLA на SO-101 той же командой lerobot-rollout, что и 05_eval.sh.
# Использование:
#   bash scripts/09_eval_xvla.sh ft      # дообученный 08_train_xvla.sh чекпоинт
#   bash scripts/09_eval_xvla.sh stock   # стоковый lerobot/xvla-base
#   bash scripts/09_eval_xvla.sh <путь или HF repo_id>  # другой чекпоинт
#
# Важно: стоковый xvla-base ожидает 3 камеры, state dim=8 и action dim=20 (ee6d),
# поэтому напрямую несовместим с SO-101 (2 камеры, state/action dim=6). Для запуска
# на роботе нужен дообученный чекпоинт с action_mode=auto; stock оставлен как baseline.
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

MODE="${1:-ft}"
case "${MODE}" in
  ft)
    POLICY_PATH="outputs/train/xvla_teabag_v1/checkpoints/last/pretrained_model"
    ROLLOUT_REPO_ID="${HF_USER}/rollout_xvla_ft"
    ;;
  stock)
    POLICY_PATH="lerobot/xvla-base"
    ROLLOUT_REPO_ID="${HF_USER}/rollout_xvla_stock"
    ;;
  *)
    POLICY_PATH="${MODE}"
    ROLLOUT_REPO_ID="${HF_USER}/rollout_xvla_custom"
    ;;
esac

echo "Политика: ${POLICY_PATH}"

# Перед запуском поставьте руку в стартовую позу: лидер не подключается,
# после эпизода follower сам возвращается в исходное положение.
#   --dataset.repo_id="${ROLLOUT_REPO_ID}" \
  #  --dataset.num_episodes=4 \
  #  --dataset.fps="${FPS}" \
  #  --dataset.episode_time_s=15 \
  #  --dataset.reset_time_s="${RESET_TIME_S}" \
  #  --dataset.push_to_hub=false \
uv run python -m soarmhardathon.yolo_stream rollout \
  --robot.type=so101_follower \
  --robot.port="${FOLLOWER_PORT}" \
  --robot.id="${FOLLOWER_ID}" \
  --robot.cameras="${CAMERAS}" \
  --policy.path="${POLICY_PATH}" \
  --rename_map='{"observation.images.front":"observation.images.image","observation.images.wrist":"observation.images.image2"}' \
  --strategy.type=base \

  --display_data=true
