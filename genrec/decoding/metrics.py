"""Metric helpers for evaluating STATIC-decoded predictions.

Thin wrappers over :class:`genrec.modules.metrics.TopKAccumulator` plus a
catalog-validity check that verifies every decoded semantic ID is a real
catalog item (the core guarantee STATIC constrained decoding provides).
"""

from __future__ import annotations

import numpy as np
import torch

from genrec.decoding.static_index import build_catalog_sids
from genrec.modules.metrics import TopKAccumulator


def catalog_sid_set(
    catalog_codes: np.ndarray | torch.Tensor,
    codebook_size: int,
    sem_id_dim: int | None = None,
) -> set[tuple[int, ...]]:
    """Return the set of valid offset-encoded SID tuples for a catalog."""
    sids = build_catalog_sids(catalog_codes, codebook_size, sem_id_dim)
    return {tuple(int(x) for x in row) for row in sids}


def fraction_valid(
    predictions: torch.Tensor,
    valid_set: set[tuple[int, ...]],
) -> float:
    """Fraction of predicted SIDs that are valid catalog items.

    Args:
        predictions: ``(B, beam, sem_id_dim)`` offset-encoded predictions.
        valid_set: Output of :func:`catalog_sid_set`.
    """
    if predictions.ndim != 3:
        raise ValueError(
            f"predictions must be rank 3 (B, beam, D); got {tuple(predictions.shape)}"
        )
    preds = predictions.detach().cpu().tolist()
    total = 0
    valid = 0
    for batch in preds:
        for beam in batch:
            total += 1
            if tuple(beam) in valid_set:
                valid += 1
    return valid / total if total else 0.0


def all_valid(predictions: torch.Tensor, valid_set: set[tuple[int, ...]]) -> bool:
    """True iff every predicted SID is a valid catalog item."""
    return fraction_valid(predictions, valid_set) == 1.0


def ranking_metrics(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    ks: list[int] | None = None,
) -> dict[str, float]:
    """Compute Recall@K / NDCG@K using the shared ``TopKAccumulator``.

    Args:
        predictions: ``(B, beam, sem_id_dim)`` predicted SIDs (offset or raw,
            must match ``targets``).
        targets: ``(B, sem_id_dim)`` ground-truth SIDs.
        ks: List of cutoffs; defaults to ``[5, 10]``.
    """
    if ks is None:
        ks = [5, 10]
    if predictions.ndim != 3:
        raise ValueError(
            f"predictions must be rank 3 (B, beam, D); got {tuple(predictions.shape)}"
        )
    if targets.ndim != 2:
        raise ValueError(f"targets must be rank 2 (B, D); got {tuple(targets.shape)}")

    acc = TopKAccumulator(ks=ks)
    acc.accumulate(targets.detach().cpu(), predictions.detach().cpu())
    return acc.reduce()


__all__ = ["catalog_sid_set", "fraction_valid", "all_valid", "ranking_metrics"]
