"""Generative recommender backbones.

Both backbones consume the same flat, offset-encoded semantic-ID sequences
produced by :func:`genrec.trainers.recommender_trainer.t5_collate` and are
trained by the same :func:`genrec.trainers.recommender_trainer.train` loop, so
they are interchangeable through ``train.model_type``:

===========================================  ==========================================
Backbone                                     Architecture
===========================================  ==========================================
:class:`~genrec.models.tiger.Tiger`          Encoder-decoder (HuggingFace T5),
                                             constrained beam search over the catalog.
:class:`~genrec.models.gpt2.GPT2`            Decoder-only autoregressive (HuggingFace
                                             GPT-2) over the same semantic IDs.
===========================================  ==========================================

The semantic IDs themselves come from :mod:`genrec.tokenizers`.
"""

from genrec.models.gpt2 import GPT2, GPT2Recommender
from genrec.models.tiger import Tiger

#: Backbone names accepted by :func:`genrec.trainers.recommender_trainer.train`.
BACKBONES = ("tiger", "gpt2")

__all__ = [
    "BACKBONES",
    "GPT2",
    "GPT2Recommender",
    "Tiger",
]
