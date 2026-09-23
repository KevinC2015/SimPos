"""Data loading and preprocessing for GenRec.

:mod:`genrec.data.amazon` is the whole data path for Amazon Reviews 2023: it
downloads a category, applies k-core filtering, renders item metadata (the ``rich``
profile by default), caches sentence embeddings, and serves semantic-ID sequences
whose codes come from any tokenizer in :mod:`genrec.tokenizers`.
"""

from genrec.data.amazon import (
    AMAZON_CATEGORIES,
    DEFAULT_ENCODER_MODEL,
    DEFAULT_ITEM_TEXT_PROFILE,
    DEFAULT_K_CORE,
    ENCODER_PRESETS,
    ITEM_TEXT_PROFILES,
    AmazonItemDataset,
    AmazonSeqDataset,
    build_catalog,
    build_item_text,
    clear_caches,
    deduplicate_mask,
    download_category,
    iter_jsonl,
    k_core_mask,
    load_catalog,
    load_user_sequences,
    profile_fields,
    resolve_encoder,
    training_item_mask,
    validate_category,
)
from genrec.data.schemas import SeqData
from genrec.data.utils import cycle

__all__ = [
    "AMAZON_CATEGORIES",
    "DEFAULT_ENCODER_MODEL",
    "DEFAULT_ITEM_TEXT_PROFILE",
    "DEFAULT_K_CORE",
    "ENCODER_PRESETS",
    "ITEM_TEXT_PROFILES",
    "AmazonItemDataset",
    "AmazonSeqDataset",
    "SeqData",
    "build_catalog",
    "build_item_text",
    "clear_caches",
    "cycle",
    "deduplicate_mask",
    "download_category",
    "iter_jsonl",
    "k_core_mask",
    "load_catalog",
    "load_user_sequences",
    "profile_fields",
    "resolve_encoder",
    "training_item_mask",
    "validate_category",
]
