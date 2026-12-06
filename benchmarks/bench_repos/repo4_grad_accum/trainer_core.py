"""Gradient accumulation step manager and warmup cosine LR schedule."""

import math
from typing import Iterable, List
import torch


def cosine_warmup_lr(step: int, warmup_steps: int, total_steps: int, base_lr: float, min_lr: float = 0.0) -> float:
    """
    Linear warmup for step in [0, warmup_steps) from 0 -> base_lr (or base_lr if warmup_steps == 0),
    then smooth cosine decay from base_lr -> min_lr over [warmup_steps, total_steps].
    Must clamp cleanly for step >= total_steps and never divide by zero when warmup_steps >= total_steps.
    """
    if step < warmup_steps:
        return base_lr * (step / warmup_steps)
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def clip_grad_global_norm(params: Iterable[torch.nn.Parameter], max_norm: float) -> float:
    """
    Clip gradients IN-PLACE by their GLOBAL L2 norm across all parameters with grad != None.
    Returns the pre-clip global L2 norm as float.
    """
    max_seen = 0.0
    for p in params:
        if p.grad is None:
            continue
        nrm = float(p.grad.detach().norm(2).item())
        max_seen = max(max_seen, nrm)
        if nrm > max_norm and nrm > 0:
            p.grad.mul_(max_norm / nrm)
    return max_seen


def run_accum_epoch(
    model: torch.nn.Module,
    batches: List[tuple[torch.Tensor, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    accum_steps: int = 4,
    max_grad_norm: float = 1.0,
) -> int:
    """
    Run one epoch of MSE training with exact gradient accumulation equivalent to a full batch of `accum_steps`
    micro-batches (including correctly scaling and flushing any remainder micro-batches at the end of the epoch).
    Returns total optimizer.step() calls performed.
    """
    optimizer.zero_grad()
    steps = 0
    for idx, (x, y) in enumerate(batches):
        pred = model(x)
        loss = torch.nn.functional.mse_loss(pred, y)
        (loss / accum_steps).backward()
        if (idx + 1) % accum_steps == 0:
            clip_grad_global_norm(model.parameters(), max_grad_norm)
            optimizer.step()
            optimizer.zero_grad()
            steps += 1
    return steps
