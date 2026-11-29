# SoArmHardathon

Обучение SO-101 задаче «положить чайный пакетик в кружку»: запись датасета телеуправлением, обучение ACT, оценка на роботе. Окружение — uv + [LeRobot](https://github.com/huggingface/lerobot).

## Структура

```text
configs/env.sh          # ВСЕ настройки: порты, камеры, датасет, чекпоинт
scripts/
  00_setup_motors.sh    # прошивка ID моторов (один раз, моторы по одному)
  01_calibrate.sh       # калибровка follower + leader
  02_teleop.sh          # проверка телеуправления
  03_record.sh          # запись датасета
  04_train.sh           # обучение ACT
  05_eval.sh            # автономные эпизоды с политикой
  05_eval_ema.sh        # то же + EMA-сглаживание действий (EMA_ALPHA в env.sh)
  06_train_smolvla.sh   # обучение SmolVLA
  08_yolo_view.sh       # YOLO-World: белый пакетик и кружка на front-камере
  yolo_stream           # YOLO overlay in the live LeRobot camera views
  08_train_xvla.sh      # дообучение X-VLA
  09_eval_xvla.sh       # оценка X-VLA: ft / stock / путь к чекпоинту
outputs/                # чекпоинты и логи обучения (создаётся автоматически)
```

## Подготовка (один раз)

```bash
uv sync                       # зависимости
hf auth login                 # для публикации датасета на HF Hub
```

Заполнить `configs/env.sh`: `HF_USER`, порты (`uv run lerobot-find-port`), камеры (`uv run lerobot-find-cameras`).

## Пайплайн

```bash
bash scripts/00_setup_motors.sh   # один раз при сборке
bash scripts/01_calibrate.sh
bash scripts/02_teleop.sh         # проверить, что follower плавно следует за leader
bash scripts/03_record.sh         # 60 успешных эпизодов
uv run lerobot-dataset-viz --repo-id <HF_USER>/so101_teabag_v1   # проверить данные
bash scripts/04_train.sh
bash scripts/05_eval.sh           # 10 автономных эпизодов, посчитать успехи
bash scripts/08_yolo_view.sh      # YOLO-World: чайный пакетик и кружка, выход — q

# X-VLA: дообучение и оценка одной и той же rollout-командой
bash scripts/08_train_xvla.sh
bash scripts/09_eval_xvla.sh ft
# bash scripts/09_eval_xvla.sh stock  # xvla-base несовместим с SO-101 без дообучения
```

Скрипты teleop, record и rollout показывают детекции пакетика и кружки поверх
обоих потоков камер в LeRobot Viewer. Детекция выполняется асинхронно и не
меняет исходные кадры, сохраняемые в датасет. Для отдельного просмотра front-
камеры доступен `bash scripts/08_yolo_view.sh`; другое устройство можно передать, например,
`bash scripts/08_yolo_view.sh --camera /dev/video0`.

## Правила записи данных

- Только успешные эпизоды: пакетик целиком в кружке, рука отведена.
- Во время записи: `→` завершить эпизод, `←` перезаписать неудачный, `↓` закончить reset.
- Стартовая поза руки всегда одинаковая; позиции кружки и пакетика — варьировать.
- Однородный фон, постоянное освещение, две камеры (сцена + wrist).
- Дозапись: `lerobot-record ... --resume=true`; новая версия данных — новый `DATASET_REPO_ID` (`_v2`).

## Итерация

Если политика ошибается — чаще всего проблема в данных: дозаписать эпизоды с вариациями там, где она ломается, собрать `v2`, переобучить. Оценивать 2–3 чекпоинта: `last` не всегда лучший (переключить `POLICY_DIR` в `configs/env.sh`).
