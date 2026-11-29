"""QLoRA-патч для PI0Fast: 4-битная квантизация языковой модели Gemma.

lerobot не умеет квантовать pi0_fast, а в bf16 веса (~5.7 ГБ) не оставляют
места для обучения на 8-ГБ карте. Патч подменяет ``PI0FastPolicy.from_pretrained``:

1. чекпоинт грузится на CPU (без пика памяти на GPU);
2. линейные слои языковой модели (attention + MLP) заменяются на
   ``bitsandbytes.Linear4bit`` (NF4) — 4 бита на вес вместо 16;
3. модель переносится на GPU, квантизация происходит при переносе.

Vision-башня, эмбеддинги и нормы остаются в bf16. Поверх квантованной базы
lerobot штатно вешает LoRA (``use_peft``) — получается классический QLoRA.
Итоговое потребление VRAM ~4.5-5 ГБ вместо ~7.5.
"""

import logging

import torch
from torch import nn

logger = logging.getLogger(__name__)

_QUANT_MODULE_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def _replace_linear_with_4bit(module: nn.Module, prefix: str = "") -> int:
    import bitsandbytes as bnb

    replaced = 0
    for name, child in list(module.named_children()):
        full_name = f"{prefix}.{name}" if prefix else name
        if isinstance(child, nn.Linear) and name.endswith(_QUANT_MODULE_SUFFIXES):
            quant = bnb.nn.Linear4bit(
                child.in_features,
                child.out_features,
                bias=child.bias is not None,
                compute_dtype=torch.bfloat16,
                compress_statistics=True,
                quant_type="nf4",
            )
            quant.weight = bnb.nn.Params4bit(child.weight.data, requires_grad=False)
            if child.bias is not None:
                quant.bias = nn.Parameter(child.bias.data, requires_grad=False)
            setattr(module, name, quant)
            replaced += 1
        else:
            replaced += _replace_linear_with_4bit(child, full_name)
    return replaced


def quantize_policy_(policy) -> None:
    """Квантовать языковую модель политики в NF4 (in-place, на CPU)."""
    language_model = policy.model.paligemma_with_expert.paligemma.model.language_model
    replaced = _replace_linear_with_4bit(language_model)
    if replaced == 0:
        raise RuntimeError("Не найдено ни одного Linear-слоя для квантизации — структура модели изменилась?")
    logger.info("QLoRA: квантовано %d Linear-слоёв языковой модели в NF4", replaced)


def apply_pi0_fast_qlora_patch() -> None:
    """Обернуть PI0FastPolicy.from_pretrained загрузкой на CPU + NF4-квантизацией."""
    from lerobot.policies.pi0_fast.modeling_pi0_fast import PI0FastPolicy

    original_from_pretrained = PI0FastPolicy.from_pretrained.__func__

    def from_pretrained(cls, pretrained_name_or_path, *, config=None, **kwargs):
        restore_device = None
        if config is not None and getattr(config, "device", None) is not None:
            restore_device = config.device
            config.device = torch.device("cpu")
        policy = original_from_pretrained(cls, pretrained_name_or_path, config=config, **kwargs)
        quantize_policy_(policy)
        target = restore_device if restore_device is not None else torch.device("cuda")
        policy.model.to(target)
        policy.config.device = target
        return policy

    PI0FastPolicy.from_pretrained = classmethod(from_pretrained)
