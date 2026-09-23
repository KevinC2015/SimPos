"""Gumbel-softmax sampling, used by the RQ-VAE GUMBEL_SOFTMAX quantization mode."""

from typing import Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

__all__ = ["gumbel_softmax_sample"]


def _sample_gumbel(shape: Tuple[int, ...], device: torch.device, eps: float = 1e-20) -> Tensor:
    """Draw i.i.d. samples from Gumbel(0, 1).

    Args:
        shape: Output shape.
        device: Device to sample on.
        eps: Floor added inside both logs to keep them finite.
    """
    uniform = torch.rand(shape, device=device)
    return -torch.log(-torch.log(uniform + eps) + eps)


def gumbel_softmax_sample(logits: Tensor, temperature: float, device: torch.device) -> Tensor:
    """Draw a relaxed one-hot sample from the Gumbel-softmax distribution.

    Args:
        logits: Unnormalised scores; the last dimension is the categorical axis.
        temperature: Relaxation temperature. Lower is closer to one-hot.
        device: Device to sample the Gumbel noise on.

    Returns:
        A tensor shaped like ``logits`` whose last dimension sums to one.
    """
    return F.softmax((logits + _sample_gumbel(logits.shape, device)) / temperature, dim=-1)
