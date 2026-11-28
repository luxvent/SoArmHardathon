#!/usr/bin/env bash
# Калибровка обеих рук. Запускать после setup-motors, повторять при смене железа.
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh

#uv run lerobot-calibrate \
#  --robot.type=so101_follower \
#  --robot.port="${FOLLOWER_PORT}" \
#  --robot.id="${FOLLOWER_ID}"

uv run lerobot-calibrate \
  --teleop.type=so101_leader \
  --teleop.port="${LEADER_PORT}" \
  --teleop.id="${LEADER_ID}"
