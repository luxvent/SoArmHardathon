#!/usr/bin/env bash
# Дообучение X-VLA (~0.9B, lerobot/xvla-base) на датасете teabag.
# action_mode=auto подгоняет выход под 6 суставных команд SO-101.
# Для экономии VRAM заморожены vision- и language-энкодеры Florence-2;
# обучаются policy transformer и soft prompts. Эффективный batch = 5 x 2 = 10.
# При повторном запуске обучение автоматически продолжается с checkpoints/last.
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATASET_REPO_ID="${HF_USER}/so101_teabag_v1_v3_20261129_142317"
DATASET_ROOT="${HOME}/.cache/huggingface/lerobot/luxvent/so101_teabag_v1_v3_20261129_142317"

OUTPUT_DIR="outputs/train/xvla_teabag_v1_v3_20261129_142317"
PRETRAINED_ARGS=(--policy.path=lerobot/xvla-base)
RESUME_ARGS=()
if [ -f "${OUTPUT_DIR}/checkpoints/last/pretrained_model/train_config.json" ]; then
  PRETRAINED_ARGS=()
  RESUME_ARGS=(
    --resume=true
    --config_path="${OUTPUT_DIR}/checkpoints/last/pretrained_model/train_config.json"
  )
fi

uv run lerobot-train \
  --dataset.repo_id="${DATASET_REPO_ID}" \
  --dataset.root="${DATASET_ROOT}" \
  "${PRETRAINED_ARGS[@]}" \
  --policy.action_mode=auto \
  --policy.dtype=bfloat16 \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --policy.freeze_vision_encoder=true \
  --policy.freeze_language_encoder=true \
  --rename_map='{"observation.images.front":"observation.images.image","observation.images.wrist":"observation.images.image2"}' \
  --output_dir="${OUTPUT_DIR}" \
  --job_name=xvla_teabag \
  --batch_size=5 \
  --accelerator.gradient_accumulation.steps=2 \
  --steps=20000 \
  --save_freq=2000 \
  --num_workers=8 \
  --prefetch_factor=4 \
  --persistent_workers=true \
  --accelerator.mixed_precision=bf16 \
  --tf32=true \
  "${RESUME_ARGS[@]}"
