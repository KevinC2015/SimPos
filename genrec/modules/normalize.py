"""
normalize
"""
import torch
from torch import nn
from torch import Tensor
from torch.nn import functional as F


def l2norm(x: Tensor, dim: int = -1, eps: float = 1e-12) -> Tensor:
    """
    L2 normalization.
    """
    return F.normalize(x, p=2, dim=dim, eps=eps)


class L2Norm(nn.Module):
    """
    L2 normalization layer.
    """
    def __init__(
        self,
        dim: int = -1,
        eps: float = 1e-12,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.
        """
        return l2norm(x, dim=self.dim, eps=self.eps)


class RMSNorm(nn.Module):
    """
    RMS normalization layer.
    """
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x: Tensor) -> Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.
        """
        output = self._norm(x.float()).to(x.dtype)
        return output * self.weight
