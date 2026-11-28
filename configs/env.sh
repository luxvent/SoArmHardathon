# Общие настройки. Подставьте свои значения один раз — все скрипты читают их отсюда.

# Hugging Face username (нужен для публикации датасета)
HF_USER="luxvent"

# Serial-порты (узнать: uv run lerobot-find-port)
FOLLOWER_PORT="/dev/ttyACM1"
LEADER_PORT="/dev/ttyACM0"
FOLLOWER_ID="my_follower"
LEADER_ID="my_leader"

# Камеры: общая сцена + wrist на захвате (узнать: uv run lerobot-find-cameras)
CAMERAS='{
  front: {type: opencv, index_or_path: /dev/video2, width: 640, height: 480, fps: 30},
  wrist: {type: opencv, index_or_path: /dev/video4, width: 640, height: 480, fps: 30, fourcc: MJPG}
}'

# Датасет. При дозаписи новых данных меняйте версию: v2, v3...
DATASET_REPO_ID="${HF_USER}/so101_teabag_v1"
TASK="Pick up the tea bag and put it into the mug"
NUM_EPISODES=60
FPS=30
EPISODE_TIME_S=25
RESET_TIME_S=10

# Чекпоинт для оценки (создаётся скриптом 04_train.sh)
POLICY_DIR="outputs/train/act_teabag/checkpoints/last/pretrained_model"
