"""Length bucketing for left-padded semantic-ID batches.

Padding a batch to the global maximum history length wastes work on every row
shorter than the longest user in the dataset. Two cooperating pieces cut that
waste while keeping the set of sequence lengths the model sees small enough for
``torch.compile`` with static shapes:

* ``t5_collate(pad_to_multiple=m)`` pads each batch to the batch maximum rounded
  up to a multiple of ``m`` instead of the global maximum.
* :class:`LengthBucketBatchSampler` groups samples whose histories fall into the
  same ``m``-token bucket, so the batch maximum is close to the batch median.

Both are opt-in; the defaults reproduce the fixed-width behaviour.
"""

from __future__ import annotations

from typing import Iterator, List, Optional, Sequence

import torch
from torch.utils.data import Dataset, Sampler

__all__ = ["history_token_lengths", "LengthBucketBatchSampler"]


def history_token_lengths(dataset: Dataset, max_history_tokens: Optional[int] = None) -> List[int]:
    """Return the flattened history length (in tokens) of every sample.

    Iterates the dataset once. Samples must expose ``item_ids`` (see
    :class:`genrec.data.schemas.SeqData`).

    Args:
        dataset: Sequence dataset.
        max_history_tokens: Cap applied by the collate (``max_seq_len *
            sem_id_dim``); lengths above it are clamped so bucketing agrees with
            what the collate will actually emit.
    """
    lengths: List[int] = []
    for index in range(len(dataset)):
        length = len(dataset[index].item_ids)
        if max_history_tokens is not None:
            length = min(length, max_history_tokens)
        lengths.append(length)
    return lengths


class LengthBucketBatchSampler(Sampler[List[int]]):
    """Yield index batches whose histories share a length bucket.

    Bucket ``k`` holds samples with ``(k - 1) * bucket_width < length <= k *
    bucket_width``. Within an epoch, each bucket is shuffled and cut into
    batches; the leftover tail of every bucket is pooled and batched together so
    that at most ``batch_size - 1`` samples are dropped per epoch (with
    ``drop_last=True``), the same as a plain shuffled loader. Batch order is
    shuffled so consecutive steps do not see monotonically increasing lengths.

    Call :meth:`set_epoch` before each epoch for a different shuffle.

    Args:
        lengths: Per-sample history length in tokens.
        batch_size: Samples per batch.
        bucket_width: Bucket granularity in tokens (use the collate's
            ``pad_to_multiple``).
        shuffle: Shuffle within buckets and the batch order.
        drop_last: Drop the final partial batch.
        seed: Base seed; the epoch is added to it.
    """

    def __init__(
        self,
        lengths: Sequence[int],
        batch_size: int,
        bucket_width: int,
        *,
        shuffle: bool = True,
        drop_last: bool = True,
        seed: int = 0,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if bucket_width <= 0:
            raise ValueError(f"bucket_width must be positive, got {bucket_width}")
        if len(lengths) == 0:
            raise ValueError("lengths must not be empty")
        self.lengths = [int(x) for x in lengths]
        self.batch_size = int(batch_size)
        self.bucket_width = int(bucket_width)
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = int(seed)
        self.epoch = 0

        buckets = {}
        for index, length in enumerate(self.lengths):
            key = max(1, -(-length // self.bucket_width))
            buckets.setdefault(key, []).append(index)
        # Sorted by bucket so pooled leftovers are as length-homogeneous as possible.
        self._buckets: List[List[int]] = [buckets[key] for key in sorted(buckets)]

    def set_epoch(self, epoch: int) -> None:
        """Select the shuffle seed for the next iteration."""
        self.epoch = int(epoch)

    def _batches(self) -> List[List[int]]:
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        batches: List[List[int]] = []
        leftovers: List[int] = []
        for bucket in self._buckets:
            order = bucket
            if self.shuffle:
                perm = torch.randperm(len(bucket), generator=generator).tolist()
                order = [bucket[i] for i in perm]
            full = len(order) // self.batch_size * self.batch_size
            for start in range(0, full, self.batch_size):
                batches.append(order[start : start + self.batch_size])
            leftovers.extend(order[full:])
        for start in range(0, len(leftovers), self.batch_size):
            batch = leftovers[start : start + self.batch_size]
            if len(batch) < self.batch_size and self.drop_last:
                continue
            batches.append(batch)
        if self.shuffle:
            perm = torch.randperm(len(batches), generator=generator).tolist()
            batches = [batches[i] for i in perm]
        return batches

    def __iter__(self) -> Iterator[List[int]]:
        return iter(self._batches())

    def __len__(self) -> int:
        total = len(self.lengths)
        if self.drop_last:
            return total // self.batch_size
        return -(-total // self.batch_size)
