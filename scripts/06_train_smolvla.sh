#!/usr/bin/env bash
# Дообучение SmolVLA (~0.5B) на датасете teabag.
# Экономия VRAM: заморожен vision-энкодер и VLM, учится только action expert.
# Эффективный batch = 2 x 2 (accumulation) = 4. Ожидает ~2-3 часа на 8GB GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATASET_REPO_ID="${HF_USER}/so101_teabag_v1_v3_20261129_142317"
DATASET_ROOT="${HOME}/.cache/huggingface/lerobot/luxvent/so101_teabag_v1_v3_20261129_142317"

uv run lerobot-train \
  --dataset.repo_id="${DATASET_REPO_ID}" \
  --dataset.root="${DATASET_ROOT}" \
  --policy.type=smolvla \
  --policy.pretrained_path=lerobot/smolvla_base \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --policy.freeze_vision_encoder=true \
  --policy.train_expert_only=true \
  --output_dir=outputs/train/smolvla_teabag_v1_v3_20261129_142317 \
  --job_name=smolvla_teabag_v1_v3 \
  --batch_size=2 \
  --accelerator.gradient_accumulation.steps=2 \
  --steps=20000 \
  --save_freq=5000 \
  --num_workers=10 \
  --prefetch_factor=6 \
  --persistent_workers=true \
  --accelerator.mixed_precision=bf16 \
  --tf32=true
#  --resume=true \
#  --config_path=outputs/train/smolvla_teabag_v2/checkpoints/last/pretrained_model/train_config.json
