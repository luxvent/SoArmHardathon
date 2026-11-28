# Общие настройки. Подставьте свои значения один раз — все скрипты читают их отсюда.

# Hugging Face username (нужен для публикации датасета)
HF_USER="Luxvent"

# Serial-порты (узнать: uv run lerobot-find-port)
FOLLOWER_PORT="/dev/ttyACM1"
LEADER_PORT="/dev/ttyACM0"
FOLLOWER_ID="my_follower"
LEADER_ID="my_leader"

# Камеры: общая сцена + wrist на захвате (узнать: uv run lerobot-find-cameras)
# Имена camera1/2/3 — под чекпоинт smolvla_teabag_dima (обучен на 3 камерах).
# Для чекпоинтов на вашем датасете (act_teabag_v2, smolvla_teabag*) верните
## имена front/wrist и уберите camera3.
CAMERAS='{
  front: {type: opencv, index_or_path: /dev/video5, width: 640, height: 480, fps: 30},
  wrist: {type: opencv, index_or_path: /dev/video3, width: 640, height: 480, fps: 30, fourcc: MJPG},
#  astra: {type: astra_depth, width: 640, height: 480, fps: 30}
}'
#  camera3: {type: opencv, index_or_path: /dev/video0, width: 640, height: 480, fps: 30}
#CAMERAS='{
#  camera1: {type: opencv, index_or_path: /dev/video2, width: 640, height: 480, fps: 30},
#  camera2: {type: opencv, index_or_path: /dev/video4, width: 640, height: 480, fps: 30, fourcc: MJPG},
#  camera3: {type: opencv, index_or_path: /dev/video0, width: 640, height: 480, fps: 30},
##  astra: {type: astra_depth, width: 640, height: 480, fps: 30}
#}'

# Датасет. При дозаписи новых данных меняйте версию: v2, v3...
DATASET_REPO_ID="${HF_USER}/so101_teabag_v2"

# Дозапись (--resume): repo_id и локальный путь канонического датасета.
# Датасет собран merge'ем из сессий ..._135032 (39 эп.) и ..._144637 (21 эп.).
DATASET_RESUME_REPO_ID="${HF_USER}/so101_teabag_v2"
DATASET_ROOT="${HOME}/.cache/huggingface/lerobot/luxvent/so101_teabag_v2"
TASK="Pick up the tea bag and put it into the mug"
NUM_EPISODES=30
FPS=30
EPISODE_TIME_S=25
RESET_TIME_S=10

# Чекпоинт для оценки (создаётся скриптом 04_train.sh)
#POLICY_DIR="outputs/train/act_teabag_v2/checkpoints/last/pretrained_model"
#POLICY_DIR="outputs/train/smolvla_teabag_dima/020000/pretrained_model"
POLICY_DIR="outputs/train/smolvla_teabag_v2/checkpoints/last/pretrained_model"

#POLICY_DIR="outputs/train/act_dima/040000/pretrained_model"
# Коэффициент EMA-сглаживания действий для 05_eval_ema.sh (0..1]
EMA_ALPHA=0.4

# Дожим клешни для 05_eval_ema.sh: если политика просит закрыть клешню сильнее
# этого порога (клешня: 0 = закрыта, ~71 = открыта), действие заменяется на
# полное закрытие. 0 = выключено.
GRIPPER_SNAP=0

