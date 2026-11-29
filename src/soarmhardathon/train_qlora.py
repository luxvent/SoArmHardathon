"""Обучение PI0Fast в QLoRA-режиме (NF4-база + LoRA) для GPU с малым объёмом VRAM.

Тот же пайплайн, что у ``lerobot-train``, но перед запуском применяется
патч :mod:`soarmhardathon.qlora`, квантующий языковую модель в 4 бита.
Аргументы CLI — те же, что у ``lerobot-train``.
"""

from lerobot.scripts.lerobot_train import main as lerobot_train_main

from soarmhardathon.qlora import apply_pi0_fast_qlora_patch


def main() -> None:
    apply_pi0_fast_qlora_patch()
    lerobot_train_main()


if __name__ == "__main__":
    main()
