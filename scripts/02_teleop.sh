#!/usr/bin/env bash
# Проверка телеуправления перед записью: leader должен плавно вести follower.
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh
#
uv run lerobot-teleoperate \
  --robot.type=so101_follower \
  --robot.port="${FOLLOWER_PORT}" \
  --robot.id="${FOLLOWER_ID}" \
  --robot.cameras="${CAMERAS}" \
  --teleop.type=so101_leader \
  --teleop.port="${LEADER_PORT}" \
  --teleop.id="${LEADER_ID}" \
  --display_data=true
