#!/usr/bin/env bash
# Дообучение ACT (ран act_dima, всего 40000 шагов, датасет Luxvent/so101_teabag_v1).
#
# Автоматически продолжает с ПОСЛЕДНЕГО чекпоинта outputs/train/act_dima/<шаг>/.
# Из-за флаки-бага PyTorch (c10 ApproximateClock "getCount is non-monotonic",
# падает случайно раз в ~10-30 мин) обучение обёрнуто в цикл перезапусков:
# после падения ран продолжается с последнего сохранённого чекпоинта.
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

RUN_DIR=outputs/train/act_dima
MAX_ATTEMPTS=8

mkdir -p logs
LOG="logs/$(date +%Y%m%d_%H%M%S)_act_dima_resume.log"

for attempt in $(seq 1 "${MAX_ATTEMPTS}"); do
  LATEST=$(ls -d "${RUN_DIR}"/[0-9]* 2>/dev/null | sort -t/ -k3 -n | tail -1)
  if [ -z "${LATEST}" ]; then
    echo "ОШИБКА: в ${RUN_DIR} нет ни одного чекпоинта для продолжения" >&2
    exit 1
  fi
  echo "=== Попытка ${attempt}/${MAX_ATTEMPTS}: продолжаем с ${LATEST} ===" | tee -a "${LOG}"

  # код 0 — обучение дошло до конца; иначе (падение) — пробуем ещё раз
  if uv run lerobot-train \
    --resume=true \
    --config_path="${LATEST}/pretrained_model/train_config.json" \
    --dataset.root="${HOME}/.cache/huggingface/lerobot/luxvent/so101_teabag_v1" \
    --output_dir="${RUN_DIR}" \
    --num_workers=8 \
    --prefetch_factor=4 \
    --persistent_workers=true \
    --tf32=true \
    2>&1 | tee -a "${LOG}"; then
    echo "=== Обучение завершено ===" | tee -a "${LOG}"
    exit 0
  fi
  echo "=== Падение (см. лог выше), перезапуск через 5 с ===" | tee -a "${LOG}"
  sleep 5
done

echo "ОШИБКА: обучение упало ${MAX_ATTEMPTS} раз подряд — смотрите ${LOG}" >&2
exit 1
