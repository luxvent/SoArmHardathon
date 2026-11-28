#!/usr/bin/env bash
# Дообучение Pi0-FAST (openpi, ~3B) в QLoRA-режиме: языковая модель квантуется
# в 4 бита (NF4, bitsandbytes), поверх — LoRA-адаптеры. Обучение идёт через
# soarmhardathon.train_qlora — тот же lerobot-train плюс патч квантизации
# (src/soarmhardathon/qlora.py).
#
# Потребление VRAM ~4.5-5 ГБ вместо ~7.5 у чистого bf16: помещается в 6 ГБ
# и может идти параллельно с оценкой политики на той же карте.
# Минус: качество чуть ниже полного fine-tune; для сравнения политик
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

# Проверка перед стартом: QLoRA-обучению нужно ~6 ГБ свободной VRAM.
# Лучше упасть сразу, чем через минуту загрузки модели.
FREE_MIB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
if [ "${FREE_MIB}" -lt 5800 ]; then
  echo "ОШИБКА: свободно ${FREE_MIB} MiB VRAM, нужно >= 5800. Завершите процессы ниже и повторите:" >&2
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv >&2
  exit 1
fi

uv run python -m soarmhardathon.train_qlora \
  --dataset.repo_id="${DATASET_REPO_ID}" \
  --policy.type=pi0_fast \
  --policy.pretrained_path=lerobot/pi0fast-base \
  --policy.text_tokenizer_name=leo009/paligemma-3b-pt-224 \
  --policy.tokenizer_max_length=64 \
  --policy.device=cuda \
  --policy.dtype=bfloat16 \
  --policy.gradient_checkpointing=true \
  --policy.use_peft=true \
  --peft.r=8 \
  --peft.lora_alpha=8 \
  --peft.target_modules='.*language_model.*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)' \
  --policy.push_to_hub=false \
  --output_dir=outputs/train/pi0fast_qlora_teabag \
  --job_name=pi0fast_qlora_teabag \
  --batch_size=1 \
  --accelerator.gradient_accumulation.steps=8 \
  --steps=20000 \
  --save_freq=5000 \
  --num_workers=4 \
  --prefetch_factor=2 \
  --persistent_workers=true \
  --accelerator.mixed_precision=bf16 \
  --tf32=true
