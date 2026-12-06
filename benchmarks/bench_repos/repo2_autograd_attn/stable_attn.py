"""Masked scaled dot-product attention and log-softmax utilities."""

import math
import torch


def masked_log_softmax(logits: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """
    Compute log_softmax over positions where mask == True.
    Positions where mask == False should have log-prob = -inf (0 probability after exp).
    If an entire slice along `dim` is masked (all False), return 0.0 everywhere on that slice
    with zero NaN in both forward and backward passes.
    """
    max_val = logits.max(dim=dim, keepdim=True).values
    shifted = logits - max_val
    masked_exp = torch.where(mask, torch.exp(shifted), torch.zeros_like(shifted))
    denom = masked_exp.sum(dim=dim, keepdim=True)
    return shifted - torch.log(denom)


def masked_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, key_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    q: [B, Tq, D], k: [B, Tk, D], v: [B, Tk, Dv]
    key_mask: [B, Tq, Tk] bool (True = keep, False = mask out).
    Returns: (output [B, Tq, Dv], attn_probs [B, Tq, Tk]) with zero NaNs even for all-False rows.
    """
    d_k = q.shape[-1]
    scores = torch.matmul(q, k.transpose(-2, -1)) / float(d_k)
    log_probs = masked_log_softmax(scores, key_mask, dim=-1)
    probs = torch.where(key_mask, torch.exp(log_probs), torch.zeros_like(log_probs))
    out = torch.matmul(probs, v)
    return out, probs
