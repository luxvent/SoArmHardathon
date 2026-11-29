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
# backend: 200 (V4L2) нужен: OpenCV CAP_ANY выбирает FFmpeg для /dev/video*,
# у которого set(width/height/fps) возвращает false.
CAMERAS='{
  front: {type: opencv, index_or_path: /dev/video2, width: 640, height: 480, fps: 30, backend: 200},
  wrist: {type: opencv, index_or_path: /dev/video4, width: 640, height: 480, fps: 30, fourcc: MJPG, backend: 200},
#  astra: {type: astra_depth, width: 640, height: 480, fps: 30}
}'
#  camera3: {type: opencv, index_or_path: /dev/video0, width: 640, height: 480, fps: 30, backend: 200}
#CAMERAS='{
#  camera1: {type: opencv, index_or_path: /dev/video4, width: 640, height: 480, fps: 30, backend: 200},
#  camera2: {type: opencv, index_or_path: /dev/video2, width: 640, height: 480, fps: 30, fourcc: MJPG, backend: 200},
#  camera3: {type: opencv, index_or_path: /dev/video0, width: 640, height: 480, fps: 30, backend: 200},
##  astra: {type: astra_depth, width: 640, height: 480, fps: 30}
#}'

# Датасет. При дозаписи новых данных меняйте версию: v2, v3...
DATASET_REPO_ID="${HF_USER}/so101_teabag_v3"

# Дозапись (--resume): repo_id и локальный путь канонического датасета. and put it into the mug
# Датасет собран merge'ем: v1 (149 эп.) + сессии v2 ..._195229 (18 эп.) и
# ..._200140 (30 эп.) = 197 эпизодов. Бэкап до слияния: so101_teabag_v1_backup_premerge.
DATASET_RESUME_REPO_ID="${HF_USER}/so101_teabag_v3"
DATASET_ROOT="${HOME}/.cache/huggingface/lerobot/luxvent/so101_teabag_v3"
TASK="Pick up the white paper pouch and put it into the mug"
NUM_EPISODES=30
FPS=30
EPISODE_TIME_S=20
RESET_TIME_S=5

# Чекпоинт для оценки (создаётся скриптом 04_train.sh)
#POLICY_DIR="outputs/train/act_teabag_v2/checkpoints/last/pretrained_model"
#POLICY_DIR="outputs/train/smolvla_teabag_dima/020000/pretrained_model"
#POLICY_DIR="outputs/train/smolvla_dima_teabag/020000/pretrained_model"
POLICY_DIR="outputs/train/smolvla_teabag_v3_batch24/checkpoints/035000/pretrained_model"
#POLICY_DIR="outputs/train/smolvla_teabag_v3_1/checkpoints/last/pretrained_model"
#POLICY_DIR="outputs/train/smolvla_teabag_v2/checkpoints/last/pretrained_model"
#POLICY_DIR="outputs/train/act_dima/040000/pretrained_model"
# Коэффициент EMA-сглаживания действий для 05_eval_ema.sh (0..1]
EMA_ALPHA=0.3

# Дожим клешни для 05_eval_ema.sh: если политика просит закрыть клешню сильнее
# этого порога (клешня: 0 = закрыта, ~71 = открыта), действие заменяется на
# полное закрытие. 0 = выключено.
GRIPPER_SNAP=0

# Скорость руки на eval (05_eval_ema.sh):
# EVAL_FPS — частота исполнения действий. Датасет записан на FPS=30; значения
# выше (36-45) проигрывают чанки действий быстрее — рука двигается быстрее,
# но динамика отличается от обучающей, хват может стать менее точным.
EVAL_FPS=30
# INFERENCE_TYPE=rtc — асинхронный инференс в фоне: без пауз между чанками
# действий (рука не "замирает" на переинференсе). Только для SmolVLA;
# ACT и pi0_fast не поддерживают — для них sync.
INFERENCE_TYPE=sync
