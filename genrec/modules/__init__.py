"""Reusable building blocks for the tokenizers and recommenders.

Losses:
    - :class:`~genrec.modules.loss.ReconstructionLoss` — MSE/cosine reconstruction
    - :class:`~genrec.modules.loss.CategoricalReconstructionLoss` — cross-entropy
      for categorical features
    - :class:`~genrec.modules.loss.QuantizeLoss` — VQ commitment loss

Metrics:
    - :class:`~genrec.modules.metrics.TopKAccumulator` — Recall@K and NDCG@K

Normalization:
    - :class:`~genrec.modules.normalize.L2Norm`, :func:`~genrec.modules.normalize.l2norm`
    - :class:`~genrec.modules.normalize.RMSNorm`

Layers and attention:
    - :class:`~genrec.modules.encoder.MLP` — RQ-VAE encoder/decoder body
    - :mod:`genrec.modules.t5` — the T5 attention stack TIGER is built on

Utilities:
    - :mod:`genrec.modules.position` — position-encoding modes shared by both backbones
    - :func:`~genrec.modules.gumbel.gumbel_softmax_sample` — RQ-VAE Gumbel mode
    - :func:`~genrec.modules.kmeans.kmeans_init_` — codebook initialisation
    - :func:`~genrec.modules.utils.parse_config`, :func:`~genrec.modules.utils.setup_logger`
"""

from genrec.modules.encoder import MLP
from genrec.modules.loss import CategoricalReconstructionLoss, QuantizeLoss, ReconstructionLoss
from genrec.modules.metrics import TopKAccumulator
from genrec.modules.normalize import L2Norm, RMSNorm, l2norm
from genrec.modules.utils import get_run_category, parse_config, setup_logger

__all__ = [
    "MLP",
    "CategoricalReconstructionLoss",
    "L2Norm",
    "QuantizeLoss",
    "RMSNorm",
    "ReconstructionLoss",
    "TopKAccumulator",
    "get_run_category",
    "l2norm",
    "parse_config",
    "setup_logger",
]
