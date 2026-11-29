"""Build a YOLO grasp TOML from three taught pickups in a local LeRobot recording."""

import argparse
import json
import os
from pathlib import Path
import tomllib

import numpy as np

from soarmhardathon.grasp_assist import ARM, GRIPPER, GraspConfig
from soarmhardathon.yolo_teabag import YoloTeabag


def build_calibration(dataset, detector, groups, settings: dict) -> dict:
    camera = settings["camera"]
    image_key = f"observation.images.{camera}"
    if image_key not in dataset.features:
        raise ValueError(f"Камера {camera!r} отсутствует в записи")
    state_key = "observation.state"
    names = list(dataset.features[state_key]["names"])
    joint_indices = [names.index(joint) for joint in ARM]
    gripper_index = names.index(GRIPPER)
    states = dataset.select_columns([state_key, "episode_index"])

    samples = []
    frame_size = None
    for frame, hover_index, pick_index in groups:
        if not 0 <= frame <= hover_index < pick_index < len(states):
            raise ValueError(f"Ожидаются индексы 0 <= кадр YOLO <= hover < pick < {len(states)}")
        hover, pick = states[hover_index], states[pick_index]
        if not states[frame]["episode_index"] == hover["episode_index"] == pick["episode_index"]:
            raise ValueError(f"Кадры {frame}, {hover_index}, {pick_index} должны быть из одного эпизода")
        hover_state = np.asarray(hover[state_key], dtype=float)
        pick_state = np.asarray(pick[state_key], dtype=float)
        gripper = hover_state[gripper_index]
        if not settings["trigger_gripper_min"] <= gripper <= 100:
            raise ValueError(f"Кадр hover {hover_index}: клешня должна быть открыта (gripper.pos={gripper:.1f})")
        angles_hover = hover_state[joint_indices]
        angles_pick = pick_state[joint_indices]
        if np.max(np.abs(angles_pick - angles_hover)) > settings["max_joint_travel"]:
            raise ValueError(f"Кадры {hover_index}, {pick_index}: движение превышает max_joint_travel")

        image = np.asarray(dataset[frame][image_key])
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[0] != 3:
            raise ValueError(f"Кадр {frame}: ожидался RGB uint8 из LeRobot в формате C×H×W")
        size = [image.shape[2], image.shape[1]]
        if frame_size is not None and size != frame_size:
            raise ValueError(f"Кадр {frame}: разрешение {size} отличается от {frame_size}")
        frame_size = size
        bags = [detection for detection in detector.detect(np.moveaxis(image, 0, -1))
                if detection.label == "teabag"]
        if len(bags) != 1:
            raise ValueError(f"Кадр {frame}: YOLO нашёл пакетиков {len(bags)}, нужен ровно один")
        samples.append({"pixels": bags[0].center.round(2).tolist(),
                        "hover": angles_hover.round(3).tolist(), "pick": angles_pick.round(3).tolist()})
    return {**settings, "frame_size": frame_size, "samples": samples}


def render_toml(values: dict, groups) -> str:
    lines = ["# Калибровка по записи LeRobot. Индексы кадров сохранены над каждой пробой."]
    for key, value in values.items():
        if key != "samples":
            lines.append(f"{key} = {json.dumps(value, ensure_ascii=False, allow_nan=False)}")
    for indices, sample in zip(groups, values["samples"], strict=True):
        frame, hover, pick = indices
        lines.extend(("", f"# Кадр YOLO {frame}, hover {hover}, pick {pick}", "[[samples]]"))
        lines.extend(f"{key} = {json.dumps(value, allow_nan=False)}" for key, value in sample.items())
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--sample", action="append", type=int, nargs=3, required=True,
                        metavar=("YOLO_FRAME", "HOVER_FRAME", "PICK_FRAME"),
                        help="Укажите три раза, по одному разу на точку калибровки")
    parser.add_argument("--template", type=Path, default=Path("configs/grasp_yolo.example.toml"))
    parser.add_argument("--output", type=Path, default=Path("configs/grasp_yolo.toml"))
    parser.add_argument("--weights", type=Path, help="По умолчанию берётся путь из шаблона")
    parser.add_argument("--camera", help="По умолчанию берётся имя камеры из шаблона")
    args = parser.parse_args()
    if len(args.sample) != 3:
        parser.error("Нужны три аргумента --sample")
    if args.output.exists():
        parser.error(f"Файл {args.output} уже существует. Укажите новый --output.")
    if not (args.root / "meta" / "info.json").is_file():
        parser.error("Укажите корень существующего локального датасета с видеозаписями")

    try:
        with args.template.open("rb") as file:
            settings = tomllib.load(file)
        if args.camera:
            settings["camera"] = args.camera
        weights = (args.weights or (args.template.parent / settings["weights"])).resolve()
        output_dir = args.output.resolve().parent
        settings["weights"] = (Path(os.path.relpath(weights, output_dir)) if weights.anchor == output_dir.anchor
                               else weights).as_posix()
        detector = YoloTeabag(weights, settings["imgsz"], settings["confidence"])

        from lerobot.datasets import LeRobotDataset

        dataset = LeRobotDataset(args.repo_id, root=args.root, download_videos=False, return_uint8=True)
        values = build_calibration(dataset, detector, args.sample, settings)
        text = render_toml(values, args.sample)
        GraspConfig.from_values(tomllib.loads(text), output_dir)
        with args.output.open("x", encoding="utf-8") as file:
            file.write(text)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Калибровка не сохранена: {exc}\n")
    print(f"Калибровка сохранена: {args.output}")
    for indices, sample in zip(args.sample, values["samples"], strict=True):
        print(f"  кадр {indices[0]}: пакетик в {sample['pixels']}")


if __name__ == "__main__":
    main()
