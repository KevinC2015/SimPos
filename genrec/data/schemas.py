"""Batch schemas exchanged between the datasets and the recommenders."""

from typing import List, NamedTuple

__all__ = ["SeqData"]


class SeqData(NamedTuple):
    """One training or evaluation sample.

    Attributes:
        user_id: Stable user bucket (see
            :func:`genrec.data.utils.stable_user_bucket`).
        item_ids: History semantic IDs, flattened: the ``sem_id_dim`` codes of the
            oldest item first, then the next item, and so on.
        target_ids: The ``sem_id_dim`` codes of the item to predict.
    """

    user_id: int
    item_ids: List[int]
    target_ids: List[int]
