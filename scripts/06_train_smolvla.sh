#!/usr/bin/env bash
# Дообучение SmolVLA (~0.5B) на датасете teabag.
# Экономия VRAM: заморожен vision-энкодер и VLM, учится только action expert.
# Эффективный batch = 4 x 2 (accumulation) = 8. Ожидает ~2-3 часа на 8GB GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATASET_REPO_ID="${HF_USER}/so101_teabag_v1"

uv run lerobot-train \
  --dataset.repo_id="${DATASET_REPO_ID}" \
  --policy.type=smolvla \
  --policy.pretrained_path=lerobot/smolvla_base \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --policy.freeze_vision_encoder=true \
  --policy.train_expert_only=true \
  --output_dir=outputs/train/smolvla_teabag_v2 \
  --job_name=smolvla_teabag \
  --batch_size=16 \
  --accelerator.gradient_accumulation.steps=2 \
  --steps=20000 \
  --save_freq=1000 \
  --num_workers=16 \
  --prefetch_factor=4 \
  --persistent_workers=true \
  --accelerator.mixed_precision=bf16 \
  --tf32=true \
  --resume=true \
  --config_path=outputs/train/smolvla_teabag_v2/checkpoints/last/pretrained_model/train_config.json
