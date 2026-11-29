#!/usr/bin/env bash
# Живой вид front-камеры (/dev/video4) с YOLO-World детекцией кружки и
# чайного пакетика. Аргументы, например --camera /dev/video0, передаются модулю.
# Не запускайте одновременно с eval/записью, если они используют ту же камеру.
# Выход — клавиша q.
set -euo pipefail
cd "$(dirname "$0")/.."

uv run python -m soarmhardathon.yolo_view "$@"
