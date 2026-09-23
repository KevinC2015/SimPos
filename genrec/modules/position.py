"""Position handling for Semantic-ID generative recommendation.

Two modes are shared by the TIGER and GPT-2 recommenders:

``original``
    Preserve the backbone default. TIGER uses T5's bucketed relative position
    bias, while GPT-2 uses its learned absolute ``wpe`` table.

``simpos``
    Add fixed item-distance and code-depth-distance attention biases::

        bias(q, k) = -simpos_item_slope * |item_q - item_k|
                     - simpos_depth_slope * |depth_q - depth_k|

    Setting ``simpos_depth_slope=0`` removes the depth term and gives item-only
    SimPos. A positive depth slope enables both terms.

For flattened token index ``r`` and ``K`` codes per item, SimPos uses zero-based
item position ``r // K`` and one-based code depth ``(r % K) + 1``.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

VALID_MODES = ("original", "simpos")

# Modes that add a fixed (non-learned) additive attention bias.
SIMPOS_MODES = ("simpos",)


def validate_slope(name: str, value: float) -> float:
    """Validate a fixed SimPos slope: must be a finite nonnegative scalar.

    Args:
        name: Human-readable name of the slope (used in error messages).
        value: The slope value to validate.

    Returns:
        The validated slope as a Python ``float``.

    Raises:
        ValueError: If ``value`` is negative or not finite.
    """
    slope = float(value)
    if not math.isfinite(slope):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if slope < 0.0:
        raise ValueError(f"{name} must be nonnegative, got {slope}")
    return slope


def build_simpos_bias(
    item_q: torch.Tensor,
    depth_q: torch.Tensor,
    item_k: torch.Tensor,
    depth_k: torch.Tensor,
    *,
    item_slope: float,
    depth_slope: float,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Return the exact fixed SimPos attention bias for query/key coordinates.

    The returned bias broadcasts against attention scores of shape
    ``(B, n_heads, Q, K)``. It is *fixed* (contains no learnable parameters) and
    the same for every head.

    Definition::

        bias(q, k) = -item_slope * |item_q - item_k|
                     -depth_slope * |depth_q - depth_k|

    Args:
        item_q: Query item-position ids. Shape ``(Q,)`` or ``(B, Q)``.
        depth_q: Query one-based depth ids. Same shape as ``item_q``.
        item_k: Key item-position ids. Shape ``(K,)`` or ``(B, K)``.
        depth_k: Key one-based depth ids. Same shape as ``item_k``.
        item_slope: Fixed nonnegative global item slope.
        depth_slope: Fixed nonnegative global depth slope. Set to zero for
            item-distance-only SimPos.
        dtype: Optional dtype for the returned tensor.

    Returns:
        A tensor of shape ``(1, 1, Q, K)`` when the coordinate inputs are 1-D,
        or ``(B, 1, Q, K)`` when they are 2-D, ready to add to attention scores.

    Raises:
        ValueError: If the query/key coordinate shapes are inconsistent or a
            slope is invalid.
    """
    item_slope = validate_slope("simpos_item_slope", item_slope)
    depth_slope = validate_slope("simpos_depth_slope", depth_slope)

    if item_q.shape != depth_q.shape:
        raise ValueError(
            f"item_q and depth_q must share a shape, got {tuple(item_q.shape)} "
            f"and {tuple(depth_q.shape)}"
        )
    if item_k.shape != depth_k.shape:
        raise ValueError(
            f"item_k and depth_k must share a shape, got {tuple(item_k.shape)} "
            f"and {tuple(depth_k.shape)}"
        )
    if item_q.ndim not in (1, 2) or item_k.ndim not in (1, 2):
        raise ValueError(
            "SimPos coordinates must be 1-D (Q,)/(K,) or 2-D (B, Q)/(B, K); got "
            f"{item_q.ndim}-D query and {item_k.ndim}-D key."
        )
    if item_q.ndim != item_k.ndim:
        raise ValueError(
            "query and key coordinates must have the same rank, got "
            f"{item_q.ndim}-D query and {item_k.ndim}-D key."
        )

    # Promote to (B, Q) / (B, K) for a uniform broadcast, remembering whether the
    # inputs were batched so we can emit (1, 1, Q, K) vs (B, 1, Q, K).
    batched = item_q.ndim == 2
    iq = item_q if batched else item_q.unsqueeze(0)
    dq = depth_q if batched else depth_q.unsqueeze(0)
    ik = item_k if batched else item_k.unsqueeze(0)
    dk = depth_k if batched else depth_k.unsqueeze(0)

    if batched and iq.shape[0] != ik.shape[0]:
        raise ValueError(
            f"batched query/key must share batch size, got {iq.shape[0]} and {ik.shape[0]}"
        )

    iq = iq.to(dtype=torch.float32)
    dq = dq.to(dtype=torch.float32)
    ik = ik.to(dtype=torch.float32)
    dk = dk.to(dtype=torch.float32)

    # (B, Q, 1) - (B, 1, K) -> (B, Q, K)
    item_dist = (iq.unsqueeze(2) - ik.unsqueeze(1)).abs()
    bias = -item_slope * item_dist
    depth_dist = (dq.unsqueeze(2) - dk.unsqueeze(1)).abs()
    bias = bias - depth_slope * depth_dist

    bias = bias.unsqueeze(1)  # (B, 1, Q, K)
    if not batched:
        # Emit a fully broadcastable (1, 1, Q, K) tensor.
        bias = bias  # already (1, 1, Q, K) since B == 1
    if dtype is not None:
        bias = bias.to(dtype=dtype)
    return bias


def validate_mode(mode: str) -> str:
    """Validate a ``position_encoding`` mode string.

    Args:
        mode: One of ``"original"`` or ``"simpos"``.

    Returns:
        The validated mode string (unchanged).

    Raises:
        ValueError: If ``mode`` is not one of the supported values.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown position_encoding={mode!r}; expected one of {VALID_MODES}.")
    return mode


def item_position_ids(
    seq_len: int,
    sem_id_dim: int,
    *,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Return zero-based item-position ids ``p(r) = r // K`` for one sequence.

    Args:
        seq_len: Number of flattened token positions ``r = 0 .. seq_len - 1``.
        sem_id_dim: Number of codes per item ``K``.
        device: Target device for the returned tensor.

    Returns:
        A ``(seq_len,)`` long tensor of item-position ids.
    """
    if sem_id_dim <= 0:
        raise ValueError(f"sem_id_dim must be positive, got {sem_id_dim}")
    r = torch.arange(seq_len, device=device, dtype=torch.long)
    return r // sem_id_dim


def code_depth_ids(
    seq_len: int,
    sem_id_dim: int,
    *,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Return one-based code-depth ids ``d(r) = (r % K) + 1`` for one sequence.

    Args:
        seq_len: Number of flattened token positions ``r = 0 .. seq_len - 1``.
        sem_id_dim: Number of codes per item ``K``.
        device: Target device for the returned tensor.

    Returns:
        A ``(seq_len,)`` long tensor of one-based depth ids in ``{1, ..., K}``.
    """
    if sem_id_dim <= 0:
        raise ValueError(f"sem_id_dim must be positive, got {sem_id_dim}")
    r = torch.arange(seq_len, device=device, dtype=torch.long)
    return (r % sem_id_dim) + 1


def t5_decoder_coords(
    positions: torch.Tensor,
    sem_id_dim: int,
    target_item_slot: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (item, depth) coordinates for T5 decoder query positions.

    The T5 decoder generates a single target item. By convention:

    * decoder position ``0`` is the decoder-start token: item slot
      ``target_item_slot`` with depth ``0`` (reserved),
    * decoder position ``pos >= 1`` is target code ``pos``: item slot
      ``target_item_slot`` with one-based depth ``((pos - 1) % K) + 1``.

    Fixing the target item at ``target_item_slot`` (``max_item_positions - 1``)
    keeps the decoder's SimPos item distance to the (right-most, most recent)
    encoder slots stable, matching the fixed-recency-slot encoder layout.

    Args:
        positions: Long tensor of absolute decoder positions (any shape).
        sem_id_dim: Codes per item ``K``.
        target_item_slot: Fixed item slot assigned to the target item.

    Returns:
        A ``(item, depth)`` tuple of tensors shaped like ``positions``.
    """
    if sem_id_dim <= 0:
        raise ValueError(f"sem_id_dim must be positive, got {sem_id_dim}")
    positions = positions.to(dtype=torch.long)
    item = torch.full_like(positions, int(target_item_slot))
    # depth 0 at position 0 (decoder-start); ((pos-1) % K) + 1 afterwards.
    depth = ((positions - 1) % sem_id_dim) + 1
    depth = depth.masked_fill(positions == 0, 0)
    return item, depth


class SimPosPositionEncoding(nn.Module):
    """Store position mode and fixed SimPos parameters.

    ``original`` preserves the backbone's native position handling. ``simpos``
    creates no learned position parameters; this container only validates its
    geometry and constructs fixed attention biases.
    """

    def __init__(
        self,
        mode: str,
        sem_id_dim: int,
        max_item_positions: int,
        simpos_item_slope: float = 0.25,
        simpos_depth_slope: float = 0.05,
    ) -> None:
        super().__init__()
        self.mode = validate_mode(mode)
        self.sem_id_dim = int(sem_id_dim)
        self.max_item_positions = int(max_item_positions)
        self.simpos_item_slope = validate_slope("simpos_item_slope", simpos_item_slope)
        self.simpos_depth_slope = validate_slope("simpos_depth_slope", simpos_depth_slope)

        if self.sem_id_dim <= 0:
            raise ValueError(f"sem_id_dim must be positive, got {sem_id_dim}")
        if self.max_item_positions <= 0:
            raise ValueError(f"max_item_positions must be positive, got {max_item_positions}")

    @property
    def is_simpos(self) -> bool:
        """Whether this module injects a fixed additive *attention-bias* signal."""
        return self.mode in SIMPOS_MODES

    def simpos_bias(
        self,
        item_q: torch.Tensor,
        depth_q: torch.Tensor,
        item_k: torch.Tensor,
        depth_k: torch.Tensor,
        *,
        dtype: Optional[torch.dtype] = None,
    ) -> Optional[torch.Tensor]:
        """Return the fixed SimPos attention bias for the given coordinates.

        Returns ``None`` outside the SimPos modes. Otherwise delegates to
        :func:`build_simpos_bias` with this module's fixed global slopes.
        """
        if not self.is_simpos:
            return None
        return build_simpos_bias(
            item_q,
            depth_q,
            item_k,
            depth_k,
            item_slope=self.simpos_item_slope,
            depth_slope=self.simpos_depth_slope,
            dtype=dtype,
        )


__all__ = [
    "VALID_MODES",
    "SIMPOS_MODES",
    "validate_mode",
    "validate_slope",
    "build_simpos_bias",
    "item_position_ids",
    "code_depth_ids",
    "t5_decoder_coords",
    "SimPosPositionEncoding",
]
