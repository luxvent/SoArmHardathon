#!/usr/bin/env bash
# Настройки камер перед записью/eval. v4l2-настройки сбрасываются при
# переподключении камеры/перезагрузке, поэтому скрипт вызывается из
# 03_record.sh и 05_eval*.sh перед стартом.
#
# Фронтовая Astra (/dev/video4): автоэкспозиция на белом столе сильно
# пересвечивает кадр -> ручная экспозиция. FRONT_EXPOSURE меньше -> темнее
# (единицы = 0.1 мс, диапазон 1..5000).
# Wrist USB-камера (/dev/video2): управления экспозицией нет, давим пересвет
# яркостью/контрастом/гаммой (подобрано по кадрам: кружка и пакетик читаются).
set -euo pipefail

FRONT_DEV="${FRONT_CAMERA_DEV:-/dev/video4}"
WRIST_DEV="${WRIST_CAMERA_DEV:-/dev/video2}"

# Камера может быть занята (например, идёт eval) — тогда пропускаем.
if v4l2-ctl -d "${FRONT_DEV}" --set-ctrl=auto_exposure=1 2>/dev/null; then
  v4l2-ctl -d "${FRONT_DEV}" --set-ctrl=exposure_time_absolute="${FRONT_EXPOSURE:-20}" >/dev/null
  v4l2-ctl -d "${FRONT_DEV}" --set-ctrl=gamma="${FRONT_GAMMA:-72}" >/dev/null
  echo "front ${FRONT_DEV}: manual exposure=${FRONT_EXPOSURE:-20}, gamma=${FRONT_GAMMA:-72}"
else
  echo "warn: ${FRONT_DEV} занята, настройки не применены" >&2
fi

if v4l2-ctl -d "${WRIST_DEV}" --set-ctrl=brightness=0 2>/dev/null; then
  v4l2-ctl -d "${WRIST_DEV}" --set-ctrl=brightness="${WRIST_BRIGHTNESS:--25}" >/dev/null
  v4l2-ctl -d "${WRIST_DEV}" --set-ctrl=contrast="${WRIST_CONTRAST:-60}" >/dev/null
  v4l2-ctl -d "${WRIST_DEV}" --set-ctrl=gamma="${WRIST_GAMMA:-130}" >/dev/null
  v4l2-ctl -d "${WRIST_DEV}" --set-ctrl=sharpness="${WRIST_SHARPNESS:-5}" >/dev/null
  echo "wrist ${WRIST_DEV}: brightness=${WRIST_BRIGHTNESS:--25}, contrast=${WRIST_CONTRAST:-60}, gamma=${WRIST_GAMMA:-130}, sharpness=${WRIST_SHARPNESS:-5}"
else
  echo "warn: ${WRIST_DEV} занята, настройки не применены" >&2
fi
