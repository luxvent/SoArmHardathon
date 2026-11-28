#!/usr/bin/env bash
# Обучение ACT. Чекпоинты: outputs/train/act_teabag/checkpoints/
# Возобновление после прерывания: добавить --resume=true
# Оценивайте на роботе 2-3 чекпоинта (last не всегда лучший).
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh

uv run lerobot-train \
  --dataset.repo_id="${DATASET_REPO_ID}" \
  --policy.type=act \
  --policy.device=cuda \
  --output_dir=outputs/train/act_teabag \
  --job_name=act_teabag \
  --batch_size=8 \
  --steps=20000 \
  --save_freq=5000 \
  --num_workers=4
