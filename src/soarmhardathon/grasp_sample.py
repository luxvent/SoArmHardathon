"""Print one calibration sample from measured positions in a LeRobot recording."""

import argparse
from pathlib import Path

from soarmhardathon.grasp_assist import ARM, GRIPPER


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--hover-index", type=int, required=True)
    parser.add_argument("--pick-index", type=int, required=True)
    parser.add_argument("--pixel", type=float, nargs=2, required=True, metavar=("X", "Y"))
    args = parser.parse_args()
    if not (args.root / "meta" / "info.json").is_file():
        parser.error("Укажите корень существующего локального датасета")

    from lerobot.datasets import LeRobotDataset

    dataset = LeRobotDataset(args.repo_id, root=args.root, download_videos=False)
    names = list(dataset.features["observation.state"]["names"])
    state = dataset.select_columns(["observation.state", "episode_index"])
    if not all(0 <= index < len(state) for index in (args.hover_index, args.pick_index)):
        parser.error("Индексы кадров должны быть внутри датасета")
    hover = state[args.hover_index]
    pick = state[args.pick_index]
    if hover["episode_index"] != pick["episode_index"]:
        parser.error("Обе позы одной пробы должны быть из одного эпизода")

    print("[[samples]]")
    print(f"pixels = {args.pixel}")
    for key, sample in (("hover", hover), ("pick", pick)):
        joints = sample["observation.state"]
        angles = [round(float(joints[names.index(name)]), 3) for name in ARM]
        print(f"{key} = {angles}  # gripper.pos = {float(joints[names.index(GRIPPER)]):.2f}")


if __name__ == "__main__":
    main()
