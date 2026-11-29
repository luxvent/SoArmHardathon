#!/usr/bin/env bash
# Record three short teleoperation episodes for the YOLO grasp calibration.
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh

scripts/apply_camera_settings.sh

timestamp="$(date +%Y%m%d_%H%M%S)"
dataset_name="${GRASP_CALIBRATION_DATASET:-grasp_yolo_calibration_${timestamp}}"
repo_id="${HF_USER}/${dataset_name}"
dataset_root="${HOME}/.cache/huggingface/lerobot/luxvent/${dataset_name}"
episodes="${GRASP_CALIBRATION_EPISODES:-3}"
episode_time="${GRASP_CALIBRATION_EPISODE_TIME_S:-20}"
reset_time="${GRASP_CALIBRATION_RESET_TIME_S:-5}"

if [[ -e "${dataset_root}" ]]; then
  printf 'Dataset already exists: %s\nSet GRASP_CALIBRATION_DATASET to a new name.\n' "${dataset_root}" >&2
  exit 1
fi

printf 'Recording %s episodes to %s\n' "${episodes}" "${dataset_root}"
printf 'Use one episode per calibration point; keep the camera and table fixed.\n'

uv run lerobot-record \
  --robot.type=so101_follower \
  --robot.port="${FOLLOWER_PORT}" \
  --robot.id="${FOLLOWER_ID}" \
  --robot.cameras="${CAMERAS}" \
  --teleop.type=so101_leader \
  --teleop.port="${LEADER_PORT}" \
  --teleop.id="${LEADER_ID}" \
  --dataset.repo_id="${repo_id}" \
  --dataset.root="${dataset_root}" \
  --dataset.single_task="Calibrate YOLO tea bag grasp" \
  --dataset.num_episodes="${episodes}" \
  --dataset.fps="${FPS}" \
  --dataset.episode_time_s="${episode_time}" \
  --dataset.reset_time_s="${reset_time}" \
  --dataset.push_to_hub=false \
  --resume=false \
  --display_data=true

printf '\nRecorded dataset:\n  repo_id: %s\n  root: %s\n' "${repo_id}" "${dataset_root}"
printf 'Use scripts/08_calibrate_yolo.sh with three --sample YOLO_FRAME HOVER_FRAME PICK_FRAME arguments to create configs/grasp_yolo.toml.\n'
