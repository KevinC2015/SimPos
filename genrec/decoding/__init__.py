"""STATIC constrained decoding for GenRec generative recommenders.

Public API:
    - :class:`StaticConstraint` — device-resident STATIC index tensors.
    - :func:`build_static_index`, :func:`build_catalog_sids` — index builders.
    - :func:`run` — shared STATIC (catalog-trie) constrained beam-search engine.
    - :func:`original_run` — original Tiger-style partition-constrained beam search
      (GenRec original; no catalog trie).
    - :class:`BeamModelAdapter`, :class:`T5Adapter`, :class:`GPT2Adapter`.
    - metric helpers: :func:`catalog_sid_set`, :func:`fraction_valid`,
      :func:`all_valid`, :func:`ranking_metrics`.

Portions (STATIC index + engine kernels) are adapted from the Apache-2.0
``static-constraint-decoding`` project; see ``ATTRIBUTION.md`` in this package.
The Tiger-style :mod:`~genrec.decoding.original_beam` engine is original GenRec
code and is *not* derived from that project.
"""

from genrec.decoding.adapters import BeamModelAdapter, GPT2Adapter, T5Adapter
from genrec.decoding.beam_engine import run
from genrec.decoding.constraints import StaticConstraint
from genrec.decoding.metrics import (
    all_valid,
    catalog_sid_set,
    fraction_valid,
    ranking_metrics,
)
from genrec.decoding.original_beam import run as original_run
from genrec.decoding.static_index import build_catalog_sids, build_static_index

__all__ = [
    "BeamModelAdapter",
    "GPT2Adapter",
    "T5Adapter",
    "StaticConstraint",
    "build_catalog_sids",
    "build_static_index",
    "run",
    "original_run",
    "catalog_sid_set",
    "fraction_valid",
    "all_valid",
    "ranking_metrics",
]
