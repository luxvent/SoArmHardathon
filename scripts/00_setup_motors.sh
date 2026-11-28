#!/usr/bin/env bash
# Прошивка ID моторов. Подключайте ТОЛЬКО ОДИН мотор к плате за раз!
# Сначала follower, затем leader — у каждого свой набор ID.
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh

#echo "=== Follower на ${FOLLOWER_PORT}. Подключите моторы по одному. ==="
#uv run lerobot-setup-motors \
#  --robot.type=so101_follower \
#  --robot.port="${FOLLOWER_PORT}"

echo "=== Leader на ${LEADER_PORT}. Подключите моторы по одному. ==="
uv run lerobot-setup-motors \
  --teleop.type=so101_leader \
  --teleop.port="${LEADER_PORT}"
