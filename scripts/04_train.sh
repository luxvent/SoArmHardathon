#!/usr/bin/env bash
# Обучение ACT. Чекпоинты: outputs/train/act_teabag/checkpoints/
# Возобновление после прерывания: добавить --resume=true
# Оценивайте на роботе 2-3 чекпоинта (last не всегда лучший).
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh

# expandable_segments снижает фрагментацию памяти на 8GB GPU
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Обучение идёт по локальной копии датасета (DATASET_ROOT), поэтому его можно
# запускать параллельно с дозаписью (03_record.sh RESUME=true).
uv run lerobot-train \
  --dataset.repo_id="${DATASET_RESUME_REPO_ID}" \
  --dataset.root="${DATASET_ROOT}" \
  --policy.type=act \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --output_dir=outputs/train/act_teabag_v2 \
  --job_name=act_teabag \
  --batch_size=8 \
  --steps=20000 \
  --save_freq=1000 \
  --num_workers=8 \
  --prefetch_factor=4 \
  --persistent_workers=true \
  --accelerator.mixed_precision=bf16 \
  --tf32=true \
  --resume=true
