#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh

uv run python -m soarmhardathon.calibrate_grasp \
  --repo-id="${DATASET_RESUME_REPO_ID}" \
  --root="${DATASET_ROOT}" \
  "$@"
