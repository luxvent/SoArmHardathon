#!/usr/bin/env bash
# Дообучение Pi0-FAST (openpi, ~3B) через LoRA — единственный способ уместить
# его в 8 GB VRAM: обучаются только адаптеры (~1% параметров), база заморожена.
#
# Это ВПРИТЫК: веса модели в bf16 ~6 GB из 7.6 доступных. Перед запуском
# закройте браузер и другие GPU-приложения (nvidia-smi должен показывать
# < 500 MiB занято). Если всё же OOM — только аренда GPU >= 24 GB.
#
# Минус LoRA: качество чуть ниже полного fine-tune; для сравнения политик
# обучайте все варианты одинаковым способом.
#
# text_tokenizer_name: google/paligemma-3b-pt-224 — gated-репозиторий,
# поэтому используем публичное зеркало с тем же токенизатором. Если примите
# лицензию на https://huggingface.co/google/paligemma-3b-pt-224, строку
# можно убрать.
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

uv run lerobot-train \
  --dataset.repo_id="${DATASET_REPO_ID}" \
  --policy.type=pi0_fast \
  --policy.pretrained_path=lerobot/pi0fast-base \
  --policy.text_tokenizer_name=leo009/paligemma-3b-pt-224 \
  --policy.device=cuda \
  --policy.dtype=bfloat16 \
  --policy.gradient_checkpointing=true \
  --policy.use_peft=true \
  --peft.r=16 \
  --peft.lora_alpha=16 \
  --policy.push_to_hub=false \
  --output_dir=outputs/train/pi0fast_lora_teabag \
  --job_name=pi0fast_lora_teabag \
  --batch_size=1 \
  --accelerator.gradient_accumulation.steps=8 \
  --steps=20000 \
  --save_freq=5000 \
  --num_workers=4 \
  --prefetch_factor=2 \
  --persistent_workers=true \
  --accelerator.mixed_precision=bf16 \
  --tf32=true
