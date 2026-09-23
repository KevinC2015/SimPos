"""Tensor container for a STATIC constrained-decoding index.

Wraps the NumPy arrays produced by :func:`genrec.decoding.static_index.build_static_index`
as torch tensors and exposes a small API for building from a raw item catalog
and moving the whole index across devices.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from genrec.decoding.static_index import build_catalog_sids, build_static_index


@dataclass
class StaticConstraint:
    """Device-resident STATIC index tensors.

    Attributes:
        packed_csr: ``(num_transitions + V, 2)`` int64 ``[token, next_state]`` table.
        indptr: ``(num_states + 2,)`` int64 CSR row pointers.
        layer_max_branches: Per-level maximum branching factors, length ``L``.
        start_mask: ``(V,)`` bool root validity mask.
        dense_mask: ``(V,) * d_dense`` bool dense validity mask.
        dense_states: ``(V,) * d_dense`` int64 dense state table.
        vocab_size: Token vocabulary size ``V``.
        sem_id_dim: Semantic-ID length ``L``.
        d_dense: Number of dense "hot head" layers.
    """

    packed_csr: torch.Tensor
    indptr: torch.Tensor
    layer_max_branches: tuple[int, ...]
    start_mask: torch.Tensor
    dense_mask: torch.Tensor
    dense_states: torch.Tensor
    vocab_size: int
    sem_id_dim: int
    d_dense: int

    @classmethod
    def from_catalog(
        cls,
        catalog_codes: np.ndarray | torch.Tensor,
        codebook_size: int,
        vocab_size: int,
        sem_id_dim: int | None = None,
        d_dense: int | None = None,
        device: torch.device | str | None = None,
    ) -> StaticConstraint:
        """Build a constraint from raw catalog codebook codes.

        Args:
            catalog_codes: ``(N, sem_id_dim)`` raw codes in ``[0, codebook_size)``.
            codebook_size: Number of codes per codebook.
            vocab_size: Model token vocabulary size.
            sem_id_dim: SID length; inferred when ``None``.
            d_dense: Number of dense layers. Defaults to 2, auto-lowered to 1
                when ``sem_id_dim == 2`` (``build_static_index`` requires
                ``d_dense < L``).
            device: Target device for the tensors.
        """
        if isinstance(catalog_codes, torch.Tensor):
            catalog_codes = catalog_codes.detach().cpu().numpy()
        sids = build_catalog_sids(catalog_codes, codebook_size, sem_id_dim)
        length = sids.shape[1]
        if length < 2:
            raise ValueError("STATIC decoding requires sem_id_dim >= 2")

        required_vocab_size = length * codebook_size + 1
        if vocab_size < required_vocab_size:
            raise ValueError(
                f"vocab_size={vocab_size} is too small for sem_id_dim={length} and "
                f"codebook_size={codebook_size}; expected at least {required_vocab_size}"
            )

        if d_dense is None:
            d_dense = 2 if length > 2 else 1
        if d_dense not in (1, 2):
            raise ValueError(
                "GenRec's STATIC beam engine supports d_dense 1 or 2; "
                f"got {d_dense}"
            )
        if d_dense >= length:
            raise ValueError(
                f"d_dense ({d_dense}) must be smaller than sem_id_dim ({length})"
            )

        packed_csr, indptr, layer_max_branches, start_mask, dense_mask, dense_states = (
            build_static_index(sids, vocab_size=vocab_size, dense_lookup_layers=d_dense)
        )

        constraint = cls(
            packed_csr=torch.from_numpy(packed_csr).long(),
            indptr=torch.from_numpy(indptr).long(),
            layer_max_branches=tuple(layer_max_branches),
            start_mask=torch.from_numpy(start_mask).bool(),
            dense_mask=torch.from_numpy(dense_mask).bool(),
            dense_states=torch.from_numpy(dense_states).long(),
            vocab_size=int(vocab_size),
            sem_id_dim=int(length),
            d_dense=int(d_dense),
        )
        if device is not None:
            constraint = constraint.to(device)
        return constraint

    def to(self, device: torch.device | str) -> StaticConstraint:
        """Return a copy with all tensors moved to ``device`` (in place)."""
        self.packed_csr = self.packed_csr.to(device)
        self.indptr = self.indptr.to(device)
        self.start_mask = self.start_mask.to(device)
        self.dense_mask = self.dense_mask.to(device)
        self.dense_states = self.dense_states.to(device)
        return self

    @property
    def device(self) -> torch.device:
        return self.packed_csr.device
