"""
Data utils
"""
import hashlib


# Number of buckets user IDs are hashed into. Kept at 10000 to preserve the
# feature-space range used by previously trained models / cached artifacts.
USER_ID_NUM_BUCKETS = 10000


def stable_user_bucket(user_id: str, num_buckets: int = USER_ID_NUM_BUCKETS) -> int:
    """Map a user ID to a deterministic bucket.

    This replaces Python's process-randomized string hash. Existing bucket
    assignments change, so regenerate data before comparing new training runs
    with old checkpoints.
    """
    if isinstance(num_buckets, bool) or not isinstance(num_buckets, int) or num_buckets <= 0:
        raise ValueError(f"num_buckets must be a positive integer, got {num_buckets}")
    digest = hashlib.md5(str(user_id).encode("utf-8")).hexdigest()
    return int(digest, 16) % num_buckets


def cycle(dataloader):
    """
    cycle dataloader never stop
    """
    while True:
        for data in dataloader:
            yield data