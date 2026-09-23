"""Semantic-ID tokenizers.

A tokenizer maps a continuous item embedding to a short tuple of discrete codes
(its *semantic ID*), which the generative recommenders in
:mod:`genrec.models` then predict autoregressively.

Both tokenizers read the same item embeddings, so
:class:`genrec.data.amazon.AmazonSeqDataset` can switch between them with a single
``tokenizer=`` argument:

========================================  =========================================
Tokenizer                                 Fitting cost / character
========================================  =========================================
:class:`~genrec.tokenizers.rqvae.RqVae`   Learned encoder/decoder, residual VQ;
                                          trained with SGD (hours).
:class:`~genrec.tokenizers.rqkmeans.RqKmeans` Residual K-means on raw embeddings;
                                              no network (minutes).
========================================  =========================================

``RqVae`` is a :class:`torch.nn.Module` and is fitted by
:mod:`genrec.trainers.rqvae_trainer`; it exposes ``get_semantic_ids`` rather than
``assign``. ``RqKmeans`` is fitted in one pass by
:mod:`genrec.trainers.rqkmeans_trainer`.
"""

from genrec.tokenizers.rqkmeans import RqKmeans, RqKmeansOutput
from genrec.tokenizers.rqvae import QuantizeForwardMode, RqVae

#: Tokenizer names accepted by :class:`genrec.data.amazon.AmazonSeqDataset`.
TOKENIZERS = ("rqvae", "rqkmeans")

__all__ = [
    "TOKENIZERS",
    "QuantizeForwardMode",
    "RqKmeans",
    "RqKmeansOutput",
    "RqVae",
]
