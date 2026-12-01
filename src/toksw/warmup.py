"""Embedding warm-up after a tokenizer swap.

For the first ``embed_warmup_tokens`` tokens only a few parameters train (at
least the embedding matrix, which GPT-2 ties to the output head); the rest of
the network stays frozen. The new rows can then settle against an intact body
instead of the body drifting to compensate for badly placed rows.

Frozen parameters get no gradient, so AdamW skips them (no update, no weight
decay, no optimizer state) until ``unfreeze`` is called.
"""
from torch import nn


def warmup_trainable(name: str) -> bool:
    """Whether the parameter ``name`` trains during the warm-up.

    ``name`` comes from ``model.named_parameters()``. The tied output head is
    not listed separately: ``lm_head.weight`` is ``transformer.wte.weight``.
    Other names: ``transformer.wpe.weight``, ``transformer.h.<i>.<...>``,
    ``transformer.ln_f.weight`` and ``transformer.ln_f.bias``.
    """
    # Only the (tied) embedding matrix: the cleanest test of "rows settle against
    # an intact body". ln_f would also rescale the old tokens' logits.
    return name == "transformer.wte.weight"


def freeze_for_warmup(model: nn.Module) -> list[str]:
    """Freeze every parameter ``warmup_trainable`` rejects; return their names."""
    named = list(model.named_parameters())
    frozen = [n for n, _ in named if not warmup_trainable(n)]
    if "transformer.wte.weight" in frozen:
        raise ValueError("the embedding matrix must train during the warm-up")
    for n, p in named:
        p.requires_grad_(n not in frozen)
    return frozen


def unfreeze(model: nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad_(True)
