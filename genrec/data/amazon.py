"""Amazon Reviews 2023 dataset: download, k-core filtering, embeddings, sequences.

This is the whole data path, in one module. Given a category name it will

1. download the raw review and metadata files on demand,
2. build a **catalog**: the k-core filtered interactions, turned into item ids and
   timestamp-ordered user histories (cached, so the multi-GB raw files are scanned
   once),
3. render each surviving item's metadata to text (the ``rich`` profile by default:
   title, price, store, features, categories, description) and cache its sentence
   embedding,
4. serve either the item embeddings (for fitting a tokenizer) or semantic-ID
   sequences (for training a recommender).

The catalog is what keeps everything aligned: it fixes the item ordering *and* the
sequences in a single artifact, so embedding row ``i`` is always item id ``i + 1``
by construction rather than by coincidence.

Schema notes (the 2023 release differs from the 2014 one):

=====================  ===========================================================
Field                  Meaning
=====================  ===========================================================
``parent_asin``        The item identifier. Metadata is keyed by it, and ``asin``
                       identifies a *variant*, so histories are built on
                       ``parent_asin``.
``user_id``            Reviewer identifier.
``timestamp``          Milliseconds since the epoch, not seconds.
``store``              The brand field.
``features``           Bullet-point list (``feature`` in the 2014 dump).
``categories``         Flat list of strings (nested lists in the 2014 dump).
``description``        List of paragraphs.
=====================  ===========================================================

Unlike the 2014 5-core files, the 2023 dump is unfiltered, so k-core filtering is
part of this pipeline rather than something Amazon did in advance.

Usage:
    python -m genrec.data.amazon --list-categories
    python -m genrec.data.amazon --category Magazine_Subscriptions --k-core 5
"""

import argparse
import functools
import gzip
import json
import logging
import os
import urllib.request
from collections import defaultdict
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import gin
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from genrec.data.schemas import SeqData
from genrec.data.utils import stable_user_bucket

logger = logging.getLogger(__name__)

#: Raw file hosts. HuggingFace serves uncompressed ``.jsonl`` (faster to stream);
#: the McAuley Lab mirror serves ``.jsonl.gz`` (smaller to download).
HF_BASE_URL = (
    "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw"
)
MCAULEY_BASE_URL = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw"

SOURCES = ("huggingface", "mcauley")

#: The 34 Amazon Reviews 2023 categories, with approximate raw sizes in thousands
#: of reviews and items. See https://amazon-reviews-2023.github.io/ for details.
#: Sizes are a guide to cost only; k-core filtering shrinks both substantially.
AMAZON_CATEGORIES: Dict[str, Dict[str, int]] = {
    "All_Beauty": {"reviews": 701, "items": 112},
    "Amazon_Fashion": {"reviews": 883, "items": 186},
    "Appliances": {"reviews": 602, "items": 94},
    "Arts_Crafts_and_Sewing": {"reviews": 2875, "items": 303},
    "Automotive": {"reviews": 7990, "items": 962},
    "Baby_Products": {"reviews": 1752, "items": 69},
    "Beauty_and_Personal_Care": {"reviews": 8673, "items": 659},
    "Books": {"reviews": 29503, "items": 4403},
    "CDs_and_Vinyl": {"reviews": 4543, "items": 527},
    "Cell_Phones_and_Accessories": {"reviews": 6954, "items": 628},
    "Clothing_Shoes_and_Jewelry": {"reviews": 32200, "items": 5813},
    "Digital_Music": {"reviews": 130, "items": 70},
    "Electronics": {"reviews": 20994, "items": 1057},
    "Gift_Cards": {"reviews": 148, "items": 2},
    "Grocery_and_Gourmet_Food": {"reviews": 5074, "items": 334},
    "Handmade_Products": {"reviews": 223, "items": 49},
    "Health_and_Household": {"reviews": 10397, "items": 613},
    "Health_and_Personal_Care": {"reviews": 494, "items": 60},
    "Home_and_Kitchen": {"reviews": 18208, "items": 2050},
    "Industrial_and_Scientific": {"reviews": 1758, "items": 295},
    "Kindle_Store": {"reviews": 5722, "items": 1198},
    "Magazine_Subscriptions": {"reviews": 89, "items": 4},
    "Movies_and_TV": {"reviews": 8259, "items": 575},
    "Musical_Instruments": {"reviews": 1137, "items": 122},
    "Office_Products": {"reviews": 5581, "items": 420},
    "Patio_Lawn_and_Garden": {"reviews": 5236, "items": 513},
    "Pet_Supplies": {"reviews": 6380, "items": 242},
    "Software": {"reviews": 459, "items": 60},
    "Sports_and_Outdoors": {"reviews": 12980, "items": 1388},
    "Subscription_Boxes": {"reviews": 15, "items": 1},
    "Tools_and_Home_Improvement": {"reviews": 10356, "items": 1019},
    "Toys_and_Games": {"reviews": 8201, "items": 835},
    "Video_Games": {"reviews": 2565, "items": 132},
    "Unknown": {"reviews": 2981, "items": 2368},
}

#: Metadata fields per item-text profile, in the order they are concatenated.
#:
#: ``rich`` is the default and the recommended setting: the free-text ``features``
#: and ``description`` fields are what make semantic IDs discriminative, which
#: shows up directly as a lower collision rate.
#:
#: ``lean`` keeps only the short catalogue fields, for ablating how much the free
#: text is worth.
ITEM_TEXT_PROFILES: Dict[str, Tuple[str, ...]] = {
    "rich": ("title", "price", "store", "features", "categories", "description"),
    "lean": ("title", "price", "store", "categories"),
}

DEFAULT_ITEM_TEXT_PROFILE = "rich"
DEFAULT_K_CORE = 5

#: Token budget per item, pinned so every encoder sees the same amount of text.
DEFAULT_MAX_SEQ_LENGTH = 256
DEFAULT_ENCODER_MODEL = "sentence-transformers/sentence-t5-xl"

# Short names accepted anywhere ``encoder_model_name`` is used. Unknown values
# remain valid and are passed through as a Hugging Face model id or local path.
ENCODER_PRESETS: Dict[str, Dict[str, object]] = {
    "sentence-t5-xl": {
        "model_name": DEFAULT_ENCODER_MODEL,
        "embedding_dim": 768,
        "document_prompt_name": None,
    },
    "qwen3-embedding-0.6b": {
        "model_name": "Qwen/Qwen3-Embedding-0.6B",
        "embedding_dim": 1024,
        "document_prompt_name": None,
    },
    "embeddinggemma-300m": {
        "model_name": "google/embeddinggemma-300m",
        "embedding_dim": 768,
        "document_prompt_name": "Retrieval-document",
    },
}

_ENCODER_ALIASES = {
    "sentence_t5_xl": "sentence-t5-xl",
    "qwen": "qwen3-embedding-0.6b",
    "qwen3": "qwen3-embedding-0.6b",
    "gemma": "embeddinggemma-300m",
    **{name: name for name in ENCODER_PRESETS},
    **{
        str(spec["model_name"]).lower(): name
        for name, spec in ENCODER_PRESETS.items()
    },
}


def resolve_encoder(
    encoder_model_name: str,
) -> Tuple[str, Optional[int], Optional[str]]:
    """Resolve a preset or preserve an arbitrary SentenceTransformer source.

    Returns:
        ``(model_name, expected_embedding_dim, document_prompt_name)``. The
        dimension and prompt are ``None`` for unregistered model ids or paths.
    """
    value = encoder_model_name.strip()
    if not value:
        raise ValueError("encoder_model_name must not be empty")
    preset_name = _ENCODER_ALIASES.get(value.lower())
    if preset_name is None:
        return value, None, None
    preset = ENCODER_PRESETS[preset_name]
    prompt_name = preset["document_prompt_name"]
    return (
        str(preset["model_name"]),
        int(preset["embedding_dim"]),
        str(prompt_name) if prompt_name is not None else None,
    )


__all__ = [
    "AMAZON_CATEGORIES",
    "DEFAULT_ENCODER_MODEL",
    "DEFAULT_ITEM_TEXT_PROFILE",
    "DEFAULT_K_CORE",
    "DEFAULT_MAX_SEQ_LENGTH",
    "ENCODER_PRESETS",
    "HF_BASE_URL",
    "ITEM_TEXT_PROFILES",
    "MCAULEY_BASE_URL",
    "SOURCES",
    "AmazonItemDataset",
    "AmazonSeqDataset",
    "build_catalog",
    "build_item_text",
    "clear_caches",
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


# ---------------------------------------------------------------------------
# Raw files
# ---------------------------------------------------------------------------
def validate_category(category: str) -> str:
    """Normalise and check a category name.

    Args:
        category: Category name; spaces and ``&`` are accepted and normalised
            (``"Video Games"`` -> ``"Video_Games"``).

    Returns:
        The canonical key of :data:`AMAZON_CATEGORIES`.

    Raises:
        ValueError: If the category is not one of the 2023 categories.
    """
    normalized = category.replace(" ", "_").replace("&", "and")
    if normalized not in AMAZON_CATEGORIES:
        raise ValueError(
            f"Unknown category {category!r}. Run "
            "`python -m genrec.data.amazon --list-categories` to see the "
            f"{len(AMAZON_CATEGORIES)} available categories."
        )
    return normalized


def _download(url: str, dest_path: str) -> None:
    """Download ``url`` to ``dest_path`` with a progress bar, skipping if present.

    Writes to a ``.part`` file and renames on success, so an interrupted download
    is never mistaken for a complete one.
    """
    if os.path.exists(dest_path):
        logger.info(f"Already downloaded: {dest_path}")
        return

    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    partial_path = f"{dest_path}.part"
    logger.info(f"Downloading {url}")
    with urllib.request.urlopen(url) as response:
        total = int(response.headers.get("content-length", 0))
        with open(partial_path, "wb") as handle:
            with tqdm(
                total=total, unit="B", unit_scale=True, desc=os.path.basename(dest_path)
            ) as progress:
                while True:
                    chunk = response.read(1 << 20)
                    if not chunk:
                        break
                    handle.write(chunk)
                    progress.update(len(chunk))
    os.replace(partial_path, dest_path)
    logger.info(f"Downloaded {dest_path}")


def download_category(
    category: str,
    root: str = "dataset/amazon2023",
    source: str = "huggingface",
) -> Tuple[str, str]:
    """Download the raw review and metadata files for one category.

    Args:
        category: Amazon 2023 category name.
        root: Dataset root; files land in ``<root>/raw/<category>/``.
        source: ``"huggingface"`` (uncompressed ``.jsonl``) or ``"mcauley"``
            (gzipped ``.jsonl.gz``).

    Returns:
        ``(reviews_path, meta_path)``.

    Raises:
        ValueError: If the category or source is unknown.
    """
    category = validate_category(category)
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}, got {source!r}")

    suffix = ".jsonl" if source == "huggingface" else ".jsonl.gz"
    base = HF_BASE_URL if source == "huggingface" else MCAULEY_BASE_URL
    raw_dir = os.path.join(root, "raw", category)

    reviews_path = os.path.join(raw_dir, f"{category}{suffix}")
    meta_path = os.path.join(raw_dir, f"meta_{category}{suffix}")
    _download(f"{base}/review_categories/{category}{suffix}", reviews_path)
    _download(f"{base}/meta_categories/meta_{category}{suffix}", meta_path)
    return reviews_path, meta_path


def _find_raw(root: str, category: str, kind: str) -> str:
    """Locate an already-downloaded raw file, whichever source provided it.

    Args:
        root: Dataset root.
        category: Canonical category name.
        kind: ``"reviews"`` or ``"meta"``.

    Returns:
        Path to the existing file.

    Raises:
        FileNotFoundError: If neither the plain nor the gzipped file is present.
    """
    stem = category if kind == "reviews" else f"meta_{category}"
    raw_dir = os.path.join(root, "raw", category)
    for suffix in (".jsonl", ".jsonl.gz"):
        path = os.path.join(raw_dir, f"{stem}{suffix}")
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        f"No {kind} file for {category} under {raw_dir}. Download it with "
        f"`python -m genrec.data.amazon --category {category}`."
    )


def iter_jsonl(path: str, limit: Optional[int] = None) -> Iterator[dict]:
    """Stream JSON objects from a ``.jsonl`` or ``.jsonl.gz`` file.

    Malformed lines are skipped rather than aborting a multi-hour scan.

    Args:
        path: File path; gzip is detected by the ``.gz`` suffix.
        limit: Stop after this many records. Useful for smoke tests.
    """
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if limit is not None and index >= limit:
                return
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


# ---------------------------------------------------------------------------
# Item text
# ---------------------------------------------------------------------------
def profile_fields(profile: str = DEFAULT_ITEM_TEXT_PROFILE) -> Tuple[str, ...]:
    """Return the metadata fields of an item-text profile.

    Raises:
        ValueError: If ``profile`` is unknown.
    """
    try:
        return ITEM_TEXT_PROFILES[profile]
    except KeyError:
        raise ValueError(
            f"Unknown item-text profile {profile!r}; available: {sorted(ITEM_TEXT_PROFILES)}"
        ) from None


def build_item_text(meta: dict, profile: str = DEFAULT_ITEM_TEXT_PROFILE) -> str:
    """Render one item's metadata into the text handed to the sentence encoder.

    Fields absent or empty are skipped rather than emitted blank, so items with
    sparse metadata do not collapse onto the same padded string. Lists are joined
    (``features``, ``categories`` and ``description`` are all lists in the 2023
    schema), and nested lists are flattened.

    Args:
        meta: One raw 2023 metadata record.
        profile: Key of :data:`ITEM_TEXT_PROFILES`; ``"rich"`` by default.

    Returns:
        The concatenated item text, possibly empty if no field is present.

    Raises:
        ValueError: If ``profile`` is unknown.
    """
    parts: List[str] = []
    for key in profile_fields(profile):
        value = meta.get(key)
        if value is None or value == "" or value == []:
            continue
        if isinstance(value, list):
            if value and isinstance(value[0], list):
                flat: List[str] = [str(item) for sub in value for item in sub]
            else:
                flat = [str(item) for item in value]
            rendered = ", ".join(piece for piece in flat if piece)
        else:
            rendered = str(value)
        if rendered:
            parts.append(rendered)
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Catalog: k-core filtering, item ids and user histories
# ---------------------------------------------------------------------------
def k_core_mask(users: np.ndarray, items: np.ndarray, k: int) -> np.ndarray:
    """Iteratively mask interactions until every user and item has >= k of them.

    Dropping a sparse user can push an item below the threshold and vice versa, so
    this repeats until the interaction count stops changing. Operates on integer
    code arrays with :func:`numpy.bincount`, which keeps a 30M-interaction category
    in a few hundred MB instead of one dict per interaction.

    Args:
        users: ``[N]`` integer user codes.
        items: ``[N]`` integer item codes.
        k: Minimum interactions per user and per item.

    Returns:
        ``[N]`` boolean mask of the surviving interactions.

    Raises:
        ValueError: If ``k`` is not positive or the inputs disagree in length.
    """
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if users.shape != items.shape:
        raise ValueError(f"users {users.shape} and items {items.shape} must match")

    keep = np.ones(users.shape[0], dtype=bool)
    n_users = int(users.max()) + 1 if users.size else 0
    n_items = int(items.max()) + 1 if items.size else 0

    for iteration in range(1, 101):
        user_counts = np.bincount(users[keep], minlength=n_users)
        item_counts = np.bincount(items[keep], minlength=n_items)
        still = keep & (user_counts[users] >= k) & (item_counts[items] >= k)
        removed = int(keep.sum() - still.sum())
        keep = still
        logger.info(
            "  %d-core iteration %d: %d interactions, %d users, %d items",
            k,
            iteration,
            int(keep.sum()),
            len(np.unique(users[keep])),
            len(np.unique(items[keep])),
        )
        if removed == 0 or not keep.any():
            break
    return keep


def deduplicate_mask(users: np.ndarray, items: np.ndarray, timestamps: np.ndarray) -> np.ndarray:
    """Mask the first chronological interaction of each (user, item) pair.

    A user can review the same ``parent_asin`` more than once, and variants of one
    product share a parent, so the raw 2023 dump contains many repeats. Left in,
    they make the next-item task partly solvable by copying the previous item, which
    inflates Recall and NDCG. They also inflate the per-user and per-item counts that
    k-core thresholds on, so this is applied *before* filtering.

    Args:
        users: ``[N]`` integer user codes.
        items: ``[N]`` integer item codes.
        timestamps: ``[N]`` interaction times.

    Returns:
        ``[N]`` boolean mask keeping the earliest occurrence of each pair.
    """
    if users.size == 0:
        return np.zeros(0, dtype=bool)
    chronological = np.argsort(timestamps, kind="stable")
    stride = int(items.max()) + 1
    pair_key = users[chronological] * stride + items[chronological]
    _, first = np.unique(pair_key, return_index=True)
    keep = np.zeros(users.shape[0], dtype=bool)
    keep[chronological[first]] = True
    return keep


def _catalog_path(root: str, category: str, k_core: int) -> str:
    """Path of the cached catalog artifact for a (category, k) pair."""
    return os.path.join(root, "processed", category, f"catalog_k{k_core}.json.gz")


def build_catalog(
    category: str,
    root: str = "dataset/amazon2023",
    k_core: int = DEFAULT_K_CORE,
    min_seq_len: int = DEFAULT_K_CORE,
    source: str = "huggingface",
    deduplicate: bool = True,
    max_reviews: Optional[int] = None,
    force: bool = False,
) -> str:
    """Build the k-core filtered catalog: item ordering plus user histories.

    Scans the raw review file once, applies :func:`k_core_mask`, assigns 1-based
    item ids, and writes a single gzipped JSON artifact holding

    ``item_asins``
        Surviving ``parent_asin`` values in item-id order, so item id ``i`` is
        ``item_asins[i - 1]`` and embedding row ``i - 1``.
    ``sequences``
        Timestamp-ordered item-id histories, one per surviving user.
    ``user_ids``
        The corresponding raw user identifiers.

    Holding the ordering and the histories in one artifact is what makes the
    embedding rows and the sequences aligned by construction.

    Args:
        category: Amazon 2023 category name.
        root: Dataset root.
        k_core: Minimum interactions per user and per item.
        min_seq_len: Drop users with fewer interactions after filtering. Leave-one-out
            consumes the last two, so values below 3 leave nothing to train on.
        source: Download source if the raw files are absent.
        deduplicate: Keep only the first interaction per (user, item) pair, before
            filtering. Leave on unless you specifically want repeat consumption;
            see :func:`deduplicate_mask`.
        max_reviews: Read only the first N reviews. For smoke tests.
        force: Rebuild even if the artifact exists.

    Returns:
        Path to the catalog artifact.

    Raises:
        ValueError: If nothing survives filtering.
    """
    category = validate_category(category)
    path = _catalog_path(root, category, k_core)
    if os.path.exists(path) and not force:
        logger.info(f"Catalog already built: {path}")
        return path

    try:
        reviews_path = _find_raw(root, category, "reviews")
    except FileNotFoundError:
        reviews_path, _ = download_category(category, root=root, source=source)

    logger.info(f"Scanning {reviews_path}")
    user_codes: Dict[str, int] = {}
    item_codes: Dict[str, int] = {}
    users: List[int] = []
    items: List[int] = []
    timestamps: List[int] = []
    for review in tqdm(iter_jsonl(reviews_path, max_reviews), desc="Reading reviews"):
        # parent_asin identifies the product; asin identifies a variant of it and
        # is not what the metadata file is keyed by.
        item = review.get("parent_asin") or review.get("asin")
        user = review.get("user_id")
        timestamp = review.get("timestamp")
        if not item or not user or timestamp is None:
            continue
        users.append(user_codes.setdefault(user, len(user_codes)))
        items.append(item_codes.setdefault(item, len(item_codes)))
        timestamps.append(int(timestamp))

    if not users:
        raise ValueError(f"No usable interactions found in {reviews_path}")
    logger.info(
        f"Read {len(users)} interactions, {len(user_codes)} users, {len(item_codes)} items"
    )

    user_array = np.asarray(users, dtype=np.int64)
    item_array = np.asarray(items, dtype=np.int64)
    # Timestamps are milliseconds in this release; seconds are plenty for ordering
    # and keep the values inside a comfortable range.
    time_array = np.asarray(timestamps, dtype=np.int64) // 1000
    del users, items, timestamps

    if deduplicate:
        keep = deduplicate_mask(user_array, item_array, time_array)
        logger.info(
            "Deduplicated (user, item) pairs: %d -> %d interactions (%.1f%% removed)",
            len(keep),
            int(keep.sum()),
            100.0 * (1.0 - keep.sum() / len(keep)),
        )
        user_array, item_array, time_array = (
            user_array[keep],
            item_array[keep],
            time_array[keep],
        )

    keep = k_core_mask(user_array, item_array, k_core)
    if not keep.any():
        raise ValueError(
            f"{k_core}-core filtering removed every interaction in {category}. "
            "Try a smaller --k-core."
        )
    user_array, item_array, time_array = user_array[keep], item_array[keep], time_array[keep]

    # Assign item ids in order of first appearance among the survivors, which makes
    # the ordering deterministic and independent of the hash seed.
    code_to_item_id: Dict[int, int] = {}
    for code in item_array:
        if code not in code_to_item_id:
            code_to_item_id[code] = len(code_to_item_id) + 1
    item_id_by_code = np.zeros(int(item_array.max()) + 1, dtype=np.int64)
    for code, item_id in code_to_item_id.items():
        item_id_by_code[code] = item_id
    item_ids = item_id_by_code[item_array]

    code_to_asin = {code: asin for asin, code in item_codes.items()}
    item_asins = [None] * len(code_to_item_id)
    for code, item_id in code_to_item_id.items():
        item_asins[item_id - 1] = code_to_asin[code]

    # Group into timestamp-ordered histories.
    order = np.argsort(time_array, kind="stable")
    grouped: Dict[int, List[int]] = defaultdict(list)
    for index in order:
        grouped[int(user_array[index])].append(int(item_ids[index]))

    code_to_user = {code: user for user, code in user_codes.items()}
    sequences: List[List[int]] = []
    sequence_users: List[str] = []
    for code, history in grouped.items():
        if len(history) >= min_seq_len:
            sequences.append(history)
            sequence_users.append(code_to_user[code])

    if not sequences:
        raise ValueError(
            f"No user has >= min_seq_len={min_seq_len} interactions in {category} "
            f"after {k_core}-core filtering."
        )

    payload = {
        "category": category,
        "k_core": k_core,
        "min_seq_len": min_seq_len,
        "deduplicated": deduplicate,
        "num_items": len(item_asins),
        "num_users": len(sequences),
        "num_interactions": int(sum(len(s) for s in sequences)),
        "item_asins": item_asins,
        "user_ids": sequence_users,
        "sequences": sequences,
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle)
    logger.info(
        f"Catalog: {payload['num_users']} users, {payload['num_items']} items, "
        f"{payload['num_interactions']} interactions -> {path}"
    )
    return path


def _file_fingerprint(path: str) -> Tuple[str, int, int]:
    """Identify a file by path, size and mtime, for cache keys."""
    info = os.stat(path)
    return (os.path.abspath(path), info.st_size, info.st_mtime_ns)


@functools.lru_cache(maxsize=4)
def _cached_catalog(fingerprint: Tuple[str, int, int]) -> Dict[str, object]:
    """Memoised catalog read, returning immutable sequences.

    A recommender run builds three datasets over one category, so the artifact
    would otherwise be parsed three times. Sequences come back as tuples because
    they are shared between those datasets and must not be mutated by one of them.
    """
    with gzip.open(fingerprint[0], "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    payload["sequences"] = tuple(tuple(sequence) for sequence in payload["sequences"])
    payload["user_ids"] = tuple(payload["user_ids"])
    payload["item_asins"] = tuple(payload["item_asins"])
    return payload


@functools.lru_cache(maxsize=4)
def _cached_embeddings(fingerprint: Tuple[str, int, int]) -> np.ndarray:
    """Memoised parquet decode, returning a read-only ``[num_items, dim]`` array.

    Read-only because the array is shared; callers needing to modify it (such as
    the train/eval row split) copy through fancy indexing anyway.

    Raises:
        ValueError: If the parquet is not in item-id order ``1..N``.
    """
    path = fingerprint[0]
    frame = pd.read_parquet(path)
    item_ids = frame["ItemID"].to_numpy()
    if not np.array_equal(item_ids, np.arange(1, len(frame) + 1)):
        raise ValueError(
            f"{path} is not in item-id order 1..N (got min={item_ids.min()}, "
            f"max={item_ids.max()}, rows={len(frame)}). Regenerate it with "
            "AmazonItemDataset(..., force_regenerate=True)."
        )
    embeddings = np.stack(frame["embedding"].to_numpy(), axis=0)
    embeddings.flags.writeable = False
    return embeddings


def clear_caches() -> None:
    """Drop the memoised catalog and embedding reads.

    Only needed when a dataset root is rewritten in place within one process
    without its size or mtime changing, which is mostly a test concern.
    """
    _cached_catalog.cache_clear()
    _cached_embeddings.cache_clear()


def load_catalog(
    root: str = "dataset/amazon2023",
    category: str = "Magazine_Subscriptions",
    k_core: int = DEFAULT_K_CORE,
) -> Dict[str, object]:
    """Load the cached catalog for a (category, k) pair.

    Args:
        root: Dataset root.
        category: Amazon 2023 category name.
        k_core: The k the catalog was built with.

    Returns:
        The catalog payload; see :func:`build_catalog`.

    Raises:
        FileNotFoundError: If the catalog has not been built yet.
    """
    category = validate_category(category)
    path = _catalog_path(root, category, k_core)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No catalog at {path}. Build it with `python -m genrec.data.amazon "
            f"--category {category} --k-core {k_core}`."
        )
    return _cached_catalog(_file_fingerprint(path))


def load_user_sequences(
    root: str = "dataset/amazon2023",
    category: str = "Magazine_Subscriptions",
    k_core: int = DEFAULT_K_CORE,
) -> Tuple[Sequence[Sequence[int]], Sequence[str], int]:
    """Load timestamp-ordered user histories over 1-based item ids.

    Args:
        root: Dataset root.
        category: Amazon 2023 category name.
        k_core: The k the catalog was built with.

    Returns:
        ``(sequences, user_ids, num_items)``.

    Raises:
        FileNotFoundError: If the catalog has not been built yet.
    """
    catalog = load_catalog(root, category, k_core)
    return catalog["sequences"], catalog["user_ids"], int(catalog["num_items"])


def training_item_mask(sequences: Sequence[Sequence[int]], num_items: int) -> np.ndarray:
    """Mask the items that appear in a training prefix of some user history.

    The last two interactions of every user are held out for validation and test
    under leave-one-out, so items occurring *only* there must not influence a
    tokenizer's codebooks. Pass the result as ``train_mask`` when fitting.

    Args:
        sequences: User histories over 1-based item ids.
        num_items: Catalogue size, i.e. number of embedding rows.

    Returns:
        ``[num_items]`` boolean array indexed by ``item_id - 1``.
    """
    mask = np.zeros(num_items, dtype=bool)
    for sequence in sequences:
        for item_id in sequence[:-2]:
            if 1 <= item_id <= num_items:
                mask[item_id - 1] = True
    return mask


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------
@gin.configurable
class AmazonItemDataset(Dataset):
    """Item catalogue with cached sentence embeddings.

    Renders each catalog item's metadata with :func:`build_item_text` and encodes it
    with a SentenceTransformer. One row per item, in item-id order, so
    ``embeddings[i]`` is item id ``i + 1``. Items whose metadata is missing from the
    raw file fall back to their ``parent_asin`` as text, which keeps that invariant
    unconditional.

    The cache is a parquet file beside a ``.meta.json`` sidecar recording the
    encoder, the item-text profile and the k used. Loading a cache whose sidecar
    disagrees with the current arguments is an error rather than a silent mismatch,
    which is what makes "did these codes come from rich metadata?" answerable later.

    Args:
        root: Dataset root.
        category: Amazon 2023 category name.
        k_core: The k the catalog was built with.
        train_test_split: ``"all"``, ``"train"`` or ``"eval"``. The latter two take
            a deterministic 95%/5% row split (seeded 42) for RQ-VAE's held-out
            reconstruction loss.
        encoder_model_name: Registered preset, SentenceTransformer model name, or
            local path. Its resolved basename is part of the cache filename.
        item_text_profile: Key of :data:`ITEM_TEXT_PROFILES`; ``"rich"`` by default.
        encode_batch_size: Sentence-encoding batch size.
        max_seq_length: Token budget per item. Encoder defaults disagree wildly
            (sentence-t5 truncates at 256 tokens, Qwen3-Embedding allows 32k), which
            both exhausts GPU memory on long ``description`` fields and makes the
            resulting embeddings incomparable. Pinning it gives every encoder the
            same budget.
        force_regenerate: Re-encode even when a matching cache exists.

    Raises:
        ValueError: If the category, ``train_test_split`` or profile is unknown, or
            if a cached parquet disagrees with these arguments.
        FileNotFoundError: If the catalog has not been built yet.
    """

    def __init__(
        self,
        root: str = "dataset/amazon2023",
        category: str = "Magazine_Subscriptions",
        k_core: int = DEFAULT_K_CORE,
        train_test_split: str = "all",
        encoder_model_name: str = DEFAULT_ENCODER_MODEL,
        item_text_profile: str = DEFAULT_ITEM_TEXT_PROFILE,
        encode_batch_size: int = 32,
        max_seq_length: int = DEFAULT_MAX_SEQ_LENGTH,
        force_regenerate: bool = False,
    ) -> None:
        if train_test_split not in ("all", "train", "eval"):
            raise ValueError(
                f"train_test_split must be 'all', 'train' or 'eval', got {train_test_split!r}"
            )
        self.fields = profile_fields(item_text_profile)
        self.root = root
        self.category = validate_category(category)
        self.k_core = k_core
        self.train_test_split = train_test_split
        (
            self.encoder_model_name,
            self.expected_embedding_dim,
            self.encoder_prompt_name,
        ) = resolve_encoder(encoder_model_name)
        self.item_text_profile = item_text_profile
        self.encode_batch_size = encode_batch_size
        self.max_seq_length = max_seq_length

        self.processed_dir = os.path.join(root, "processed", self.category)
        encoder_short_name = os.path.basename(self.encoder_model_name.rstrip("/"))
        self.parquet_path = os.path.join(
            self.processed_dir, f"item_emb_{encoder_short_name}_k{k_core}.parquet"
        )
        self.manifest_path = f"{self.parquet_path}.meta.json"

        self.catalog = load_catalog(root, self.category, k_core)
        # The sidecar is written only after the parquet lands, so a parquet without
        # one is an interrupted encode rather than a usable cache.
        complete = os.path.exists(self.parquet_path) and os.path.exists(self.manifest_path)
        if os.path.exists(self.parquet_path) and not complete:
            logger.warning(
                "%s has no sidecar, so a previous encode was interrupted; re-encoding.",
                self.parquet_path,
            )
        if complete and not force_regenerate:
            self._load_embeddings()
        else:
            self._generate_embeddings()

        self.num_items = len(self.embeddings)
        self._apply_split()

    def _manifest(self) -> Dict[str, object]:
        """Describe the cache contents so a stale cache can be detected."""
        return {
            "encoder_model_name": self.encoder_model_name,
            "encoder_prompt_name": self.encoder_prompt_name,
            "item_text_profile": self.item_text_profile,
            "item_text_fields": list(self.fields),
            "category": self.category,
            "k_core": self.k_core,
            "max_seq_length": self.max_seq_length,
        }

    def _load_embeddings(self) -> None:
        """Load the cached parquet, validating its sidecar and row ordering."""
        self._validate_manifest()
        self.embeddings = _cached_embeddings(_file_fingerprint(self.parquet_path))
        self.dim = self.embeddings.shape[-1]
        self._validate_embedding_dim()
        expected = int(self.catalog["num_items"])
        if len(self.embeddings) != expected:
            raise ValueError(
                f"{self.parquet_path} holds {len(self.embeddings)} rows but the catalog "
                f"has {expected} items. Regenerate it with force_regenerate=True."
            )
        logger.info(f"Loaded {len(self.embeddings)} embeddings from {self.parquet_path}")

    def _validate_embedding_dim(self) -> None:
        """Check a registered encoder's output width against its model contract."""
        if (
            self.expected_embedding_dim is not None
            and self.dim != self.expected_embedding_dim
        ):
            raise ValueError(
                f"Encoder {self.encoder_model_name!r} should produce "
                f"{self.expected_embedding_dim}-dimensional embeddings, but "
                f"{self.parquet_path} contains width {self.dim}. Regenerate the cache "
                "or use the model id that created it."
            )

    def _validate_manifest(self) -> None:
        """Fail on a cache built with a different encoder, profile or k."""
        with open(self.manifest_path, encoding="utf-8") as handle:
            cached = json.load(handle)
        wanted = self._manifest()
        mismatched = {
            key: (cached.get(key), wanted[key]) for key in wanted if cached.get(key) != wanted[key]
        }
        if mismatched:
            details = "; ".join(
                f"{key}: cached={old!r} requested={new!r}" for key, (old, new) in mismatched.items()
            )
            raise ValueError(
                f"Cached embeddings {self.parquet_path} were built with different settings "
                f"({details}). Use a different encoder_model_name, or pass "
                "force_regenerate=True to rebuild the cache."
            )

    def _generate_embeddings(self) -> None:
        """Encode every catalog item and write the parquet cache and sidecar."""
        from sentence_transformers import SentenceTransformer

        os.makedirs(self.processed_dir, exist_ok=True)
        item_asins: Sequence[str] = self.catalog["item_asins"]
        wanted = {asin: index for index, asin in enumerate(item_asins)}

        meta_path = _find_raw(self.root, self.category, "meta")
        logger.info(
            f"Reading metadata from {meta_path} "
            f"(profile={self.item_text_profile}, fields={self.fields})"
        )
        texts: List[str] = [""] * len(item_asins)
        found = 0
        for meta in tqdm(iter_jsonl(meta_path), desc="Reading metadata"):
            index = wanted.get(meta.get("parent_asin"))
            if index is None:
                continue
            texts[index] = build_item_text(meta, self.item_text_profile)
            found += 1

        fallbacks = 0
        for index, text in enumerate(texts):
            if not text.strip():
                texts[index] = item_asins[index]
                fallbacks += 1
        logger.info(f"Metadata found for {found}/{len(item_asins)} items")
        if fallbacks:
            logger.warning(
                "%d/%d items have no usable metadata text; used parent_asin instead",
                fallbacks,
                len(texts),
            )

        logger.info(
            f"Encoding {len(texts)} items with {self.encoder_model_name} "
            f"(max_seq_length={self.max_seq_length}, batch={self.encode_batch_size})"
        )
        model = SentenceTransformer(self.encoder_model_name)
        # Cap the token budget. Encoder defaults disagree by two orders of magnitude
        # (sentence-t5 truncates at 256 tokens, Qwen3-Embedding allows 32k), which
        # exhausts GPU memory on long descriptions and would make the embeddings
        # incomparable across encoders.
        model.max_seq_length = self.max_seq_length
        encode_kwargs = {
            "batch_size": self.encode_batch_size,
            "show_progress_bar": True,
        }
        if self.encoder_prompt_name is not None:
            encode_kwargs["prompt_name"] = self.encoder_prompt_name
        embeddings = np.asarray(model.encode(texts, **encode_kwargs), dtype=np.float32)
        if embeddings.ndim != 2 or embeddings.shape[0] != len(texts):
            raise ValueError(
                f"Encoder {self.encoder_model_name!r} returned shape {embeddings.shape}; "
                f"expected ({len(texts)}, embedding_dim)."
            )
        self.dim = int(embeddings.shape[1])
        self._validate_embedding_dim()

        frame = pd.DataFrame(
            {
                "ItemID": list(range(1, len(texts) + 1)),
                "embedding": [row.tolist() for row in embeddings],
            }
        )
        # Write to a temporary file and rename, so an interrupted or failed encode
        # can never leave a truncated parquet that a later run mistakes for a cache.
        partial_path = f"{self.parquet_path}.part"
        frame.to_parquet(partial_path, index=False)
        os.replace(partial_path, self.parquet_path)
        with open(self.manifest_path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    **self._manifest(),
                    "embedding_dim": self.dim,
                    "num_items": len(texts),
                    "metadata_found": found,
                    "metadata_fallbacks": fallbacks,
                },
                handle,
                indent=2,
                sort_keys=True,
            )
        logger.info(f"Saved embeddings to {self.parquet_path}")

        self.embeddings = np.stack(frame["embedding"].to_numpy(), axis=0)
        self.dim = self.embeddings.shape[-1]

    def _apply_split(self) -> None:
        """Take the deterministic 95%/5% train/eval row split."""
        if self.train_test_split == "all":
            return
        generator = torch.Generator()
        generator.manual_seed(42)
        is_train = (torch.rand(len(self.embeddings), generator=generator) > 0.05).numpy()
        self.embeddings = self.embeddings[
            is_train if self.train_test_split == "train" else ~is_train
        ]

    def __len__(self) -> int:
        return len(self.embeddings)

    def __getitem__(self, idx: int) -> List[float]:
        return self.embeddings[idx].tolist()


@gin.configurable
class AmazonSeqDataset(Dataset):
    """Sequence dataset for the TIGER / GPT-2 recommenders.

    Loads the catalog's user histories, turns every item into a semantic ID with the
    selected ``tokenizer``, and emits :class:`~genrec.data.schemas.SeqData` samples.

    Tokenizers (all read the *same* embeddings from :class:`AmazonItemDataset`, so
    only the quantizer differs):

    ``"rqvae"``
        Load an RQ-VAE checkpoint (``pretrained_rqvae_path``) and quantize.
    ``"rqkmeans"``
        Load a fitted :class:`~genrec.tokenizers.rqkmeans.RqKmeans` and assign.

    Sampling protocol (leave-one-out), for a history of length ``n``:

    * ``train``: history ``seq[:i]`` predicts ``seq[i]`` for ``i`` in ``1..n-3``.
    * ``valid``: history ``seq[:n-2]`` predicts ``seq[n-2]``.
    * ``test``: history ``seq[:n-1]`` predicts ``seq[n-1]``.

    Args:
        root: Dataset root.
        category: Amazon 2023 category name.
        k_core: The k the catalog was built with.
        train_test_split: ``"train"``, ``"valid"`` or ``"test"``.
        max_seq_len: Maximum history length in items.
        tokenizer: ``"rqvae"`` or ``"rqkmeans"``.
        n_codebook: Codes per item the tokenizer must produce.
        codebook_size: Codes per codebook; codes must fall in ``[0, size)``.
        add_disambiguation: Append one extra code making colliding IDs unique, so
            ``sem_id_dim`` becomes ``n_codebook + 1``.
        encoder_model_name: Sentence encoder preset, model id, or local path for
            the embedding cache.
        item_text_profile: Item-text profile for the embedding cache.
        pretrained_rqvae_path: RQ-VAE checkpoint; ``{category}`` is substituted.
            Always accepted because the trainer may pass it unconditionally.
        rqvae_input_dim: Optional RQ-VAE encoder input width. ``None`` infers it
            from the selected embedding cache.
        rqvae_embed_dim: RQ-VAE latent width.
        rqvae_hidden_dims: RQ-VAE encoder hidden widths.
        rqkmeans_path: ``rqkmeans.pt`` path; ``{category}`` is substituted.

    Raises:
        ValueError: On an unknown tokenizer or split, a missing artifact path, or a
            code matrix whose shape or range disagrees with ``n_codebook`` /
            ``codebook_size`` / the catalogue size.
    """

    def __init__(
        self,
        root: str = "dataset/amazon2023",
        category: str = "Magazine_Subscriptions",
        k_core: int = DEFAULT_K_CORE,
        train_test_split: str = "train",
        max_seq_len: int = 20,
        tokenizer: str = "rqkmeans",
        n_codebook: int = 3,
        codebook_size: int = 256,
        add_disambiguation: bool = False,
        encoder_model_name: str = DEFAULT_ENCODER_MODEL,
        item_text_profile: str = DEFAULT_ITEM_TEXT_PROFILE,
        pretrained_rqvae_path: str = "out/rqvae/{category}/checkpoint.pt",
        rqvae_input_dim: Optional[int] = None,
        rqvae_embed_dim: int = 32,
        rqvae_hidden_dims: Optional[List[int]] = None,
        rqkmeans_path: Optional[str] = None,
    ) -> None:
        from genrec.tokenizers import TOKENIZERS

        if tokenizer not in TOKENIZERS:
            raise ValueError(f"tokenizer must be one of {TOKENIZERS}, got {tokenizer!r}")
        if train_test_split not in ("train", "valid", "test"):
            raise ValueError(
                f"train_test_split must be 'train', 'valid' or 'test', "
                f"got {train_test_split!r}"
            )

        self.root = root
        self.category = validate_category(category)
        self.k_core = k_core
        self.train_test_split = train_test_split
        self._max_seq_len = max_seq_len
        self.tokenizer = tokenizer
        self.n_codebook = n_codebook
        self.codebook_size = codebook_size
        self.add_disambiguation = add_disambiguation

        item_dataset = AmazonItemDataset(
            root=root,
            category=self.category,
            k_core=k_core,
            train_test_split="all",
            encoder_model_name=encoder_model_name,
            item_text_profile=item_text_profile,
        )
        self.item_embeddings = torch.tensor(item_dataset.embeddings, dtype=torch.float32)

        if tokenizer == "rqvae":
            codes = self._rqvae_codes(
                pretrained_rqvae_path.format(category=self.category),
                rqvae_input_dim,
                rqvae_embed_dim,
                rqvae_hidden_dims or [512, 256, 128, 64],
            )
        elif tokenizer == "rqkmeans":
            codes = self._rqkmeans_codes(rqkmeans_path)
        else:  # Guard against an inconsistent tokenizer registry.
            raise AssertionError(f"Unhandled tokenizer: {tokenizer!r}")

        self.sem_ids_list = self._validate_codes(codes).tolist()
        logger.info(
            "tokenizer=%s category=%s items=%d codes/item=%d add_disambiguation=%s",
            tokenizer,
            self.category,
            len(self.sem_ids_list),
            n_codebook,
            add_disambiguation,
        )
        if self.add_disambiguation:
            self.sem_ids_list = self._add_disambiguation_suffix(self.sem_ids_list)

        self.sequences, self.user_ids, _ = load_user_sequences(root, self.category, k_core)
        self._generate_samples()

    @property
    def sem_id_dim(self) -> int:
        """Codes per item actually emitted, including any disambiguation code."""
        return self.n_codebook + (1 if self.add_disambiguation else 0)

    @property
    def max_seq_len(self) -> int:
        """Maximum history length in items."""
        return self._max_seq_len

    # ------------------------------------------------------------- tokenizers
    def _validate_codes(self, codes: np.ndarray) -> np.ndarray:
        """Check the code matrix against the catalogue and codebook geometry."""
        codes = np.asarray(codes, dtype=np.int64)
        num_items = self.item_embeddings.shape[0]
        if codes.ndim != 2:
            raise ValueError(f"{self.tokenizer} codes must be 2-D, got shape {codes.shape}")
        if codes.shape[0] != num_items:
            raise ValueError(
                f"{self.tokenizer} produced {codes.shape[0]} code rows but the catalogue has "
                f"{num_items} items (category={self.category}, root={self.root})"
            )
        if codes.shape[1] != self.n_codebook:
            raise ValueError(
                f"{self.tokenizer} produced {codes.shape[1]} codes per item but "
                f"n_codebook={self.n_codebook} was expected"
            )
        if codes.min() < 0 or codes.max() >= self.codebook_size:
            raise ValueError(
                f"{self.tokenizer} codes out of range [0, {self.codebook_size}): "
                f"min={codes.min()} max={codes.max()}"
            )
        return codes

    def _rqvae_codes(
        self,
        checkpoint_path: str,
        input_dim: Optional[int],
        embed_dim: int,
        hidden_dims: List[int],
    ) -> np.ndarray:
        """Quantize the item embeddings with a pretrained RQ-VAE checkpoint."""
        from genrec.tokenizers.rqvae import RqVae

        if not os.path.exists(checkpoint_path):
            raise ValueError(
                f"RQ-VAE checkpoint not found: {checkpoint_path}. Train one with "
                "`python -m genrec.trainers.rqvae_trainer config/tokenizer/rqvae.gin "
                "--category <category>`."
            )
        embedding_dim = int(self.item_embeddings.shape[1])
        if input_dim is None:
            input_dim = embedding_dim
        elif input_dim != embedding_dim:
            raise ValueError(
                f"AmazonSeqDataset.rqvae_input_dim={input_dim} but the selected "
                f"encoder cache has width {embedding_dim}. Remove the explicit "
                "rqvae_input_dim binding to infer it automatically."
            )
        rqvae = RqVae(
            input_dim=input_dim,
            embed_dim=embed_dim,
            hidden_dims=hidden_dims,
            codebook_size=self.codebook_size,
            codebook_kmeans_init=False,
            codebook_normalize=False,
            codebook_sim_vq=False,
            n_layers=self.n_codebook,
            n_cat_features=0,
            commitment_weight=0.25,
        )
        rqvae.load_pretrained(checkpoint_path)
        rqvae.eval()
        with torch.no_grad():
            return rqvae.get_semantic_ids(self.item_embeddings).sem_ids.cpu().numpy()

    def _rqkmeans_codes(self, rqkmeans_path: Optional[str]) -> np.ndarray:
        """Assign codes with a fitted RQ-KMeans quantizer."""
        from genrec.tokenizers.rqkmeans import RqKmeans

        if not rqkmeans_path:
            raise ValueError("tokenizer='rqkmeans' requires rqkmeans_path")
        path = rqkmeans_path.format(category=self.category)
        if not os.path.exists(path):
            raise ValueError(
                f"RQ-KMeans checkpoint not found: {path}. Fit one with "
                "`python -m genrec.trainers.rqkmeans_trainer config/tokenizer/rqkmeans.gin "
                "--category <category>`."
            )
        quantizer = RqKmeans.load(path)
        return np.asarray(quantizer.assign(self.item_embeddings.numpy().astype(np.float32)).sem_ids)

    # ------------------------------------------------------------------ samples
    def _add_disambiguation_suffix(self, sem_ids_list: List[List[int]]) -> List[List[int]]:
        """Append a per-collision-group counter so every semantic ID is unique.

        Items sharing a code tuple get suffixes ``0, 1, 2, ...`` in item order::

            item A: [23, 45, 67] -> [23, 45, 67, 0]
            item B: [23, 45, 67] -> [23, 45, 67, 1]
        """
        code_to_items: Dict[tuple, List[int]] = defaultdict(list)
        for item_index, codes in enumerate(sem_ids_list):
            code_to_items[tuple(codes)].append(item_index)

        groups = [items for items in code_to_items.values() if len(items) > 1]
        logger.info(
            "Semantic ID collisions: %d groups, %d items affected, max group size %d",
            len(groups),
            sum(len(items) for items in groups),
            max((len(items) for items in code_to_items.values()), default=0),
        )

        ranks: Dict[int, int] = {}
        for items in code_to_items.values():
            ranks.update((item_index, rank) for rank, item_index in enumerate(items))
        return [codes + [ranks[i]] for i, codes in enumerate(sem_ids_list)]

    def _generate_samples(self) -> None:
        """Index the (sequence, target position) pair behind every sample.

        All three splits reduce to the same pair, so a sample is two integers in a
        NumPy array rather than a dict holding its own copy of the history.
        :meth:`__getitem__` slices the history lazily::

            history = sequence[max(0, position - max_seq_len):position]
            target  = sequence[position]
        """
        if self.train_test_split == "train":
            positions = [
                position
                for sequence in self.sequences
                for position in range(1, len(sequence) - 2)
            ]
            sequence_indices = [
                index
                for index, sequence in enumerate(self.sequences)
                for _ in range(1, len(sequence) - 2)
            ]
        else:
            offset = 2 if self.train_test_split == "valid" else 1
            positions = [len(sequence) - offset for sequence in self.sequences]
            sequence_indices = list(range(len(self.sequences)))

        count = len(positions)
        self._sample_sequence = np.fromiter(sequence_indices, dtype=np.int32, count=count)
        self._sample_position = np.fromiter(positions, dtype=np.int32, count=count)
        # One bucket per user, not per sample: the hash is the same for every sample
        # a user contributes.
        self._user_buckets = [stable_user_bucket(user_id) for user_id in self.user_ids]

        logger.info(f"Generated {count} samples for {self.train_test_split}")

    def _codes_for(self, item_id: int) -> List[int]:
        """Return the semantic ID of a 1-based item id.

        Raises:
            IndexError: If the item id has no codes, which means the embedding cache
                and the catalog disagree.
        """
        index = item_id - 1
        if not 0 <= index < len(self.sem_ids_list):
            raise IndexError(
                f"item id {item_id} has no semantic ID ({len(self.sem_ids_list)} items in the "
                "catalogue); the embedding cache and the catalog disagree — rebuild with "
                "AmazonItemDataset(..., force_regenerate=True)."
            )
        return self.sem_ids_list[index]

    def __len__(self) -> int:
        return len(self._sample_position)

    def __getitem__(self, idx: int) -> SeqData:
        sequence_index = self._sample_sequence[idx]
        position = int(self._sample_position[idx])
        sequence = self.sequences[sequence_index]

        item_sem_ids: List[int] = []
        for item_id in sequence[max(0, position - self._max_seq_len) : position]:
            item_sem_ids.extend(self._codes_for(item_id))

        return SeqData(
            user_id=self._user_buckets[sequence_index],
            item_ids=item_sem_ids,
            target_ids=self._codes_for(sequence[position]),
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    """Parse the command-line arguments of the data-preparation entry point."""
    parser = argparse.ArgumentParser(
        description="Download and k-core filter an Amazon Reviews 2023 category."
    )
    parser.add_argument("--category", help="Category name, e.g. Magazine_Subscriptions.")
    parser.add_argument("--root", default="dataset/amazon2023", help="Dataset root.")
    parser.add_argument(
        "--k-core", type=int, default=DEFAULT_K_CORE, help="Minimum interactions per user and item."
    )
    parser.add_argument(
        "--min-seq-len",
        type=int,
        default=None,
        help="Minimum interactions per user after filtering (defaults to --k-core).",
    )
    parser.add_argument("--source", default="huggingface", choices=SOURCES)
    parser.add_argument(
        "--keep-duplicates",
        action="store_true",
        help="Keep repeat (user, item) interactions instead of only the first.",
    )
    parser.add_argument(
        "--max-reviews", type=int, default=None, help="Read only the first N reviews."
    )
    parser.add_argument("--force", action="store_true", help="Rebuild an existing catalog.")
    parser.add_argument(
        "--list-categories", action="store_true", help="List the available categories and exit."
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Optional[Iterable[str]] = None) -> int:
    """Download and build the catalog for one category.

    Returns:
        Process exit status.
    """
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.list_categories:
        print(f"{len(AMAZON_CATEGORIES)} Amazon Reviews 2023 categories "
              f"(sizes in thousands, before k-core filtering):\n")
        print(f"  {'category':32s} {'reviews':>10s} {'items':>8s}")
        for name, size in sorted(AMAZON_CATEGORIES.items()):
            print(f"  {name:32s} {size['reviews']:>10,} {size['items']:>8,}")
        return 0

    if not args.category:
        print("error: --category is required (or use --list-categories)")
        return 2

    path = build_catalog(
        category=args.category,
        root=args.root,
        k_core=args.k_core,
        min_seq_len=args.min_seq_len if args.min_seq_len is not None else args.k_core,
        source=args.source,
        deduplicate=not args.keep_duplicates,
        max_reviews=args.max_reviews,
        force=args.force,
    )
    catalog = load_catalog(args.root, args.category, args.k_core)
    print(
        f"\n{catalog['category']}: {catalog['num_users']:,} users, "
        f"{catalog['num_items']:,} items, {catalog['num_interactions']:,} interactions "
        f"({args.k_core}-core)\n  -> {path}"
    )
    print(
        "\nNext: encode the item metadata, then fit a tokenizer:\n"
        f"  python scripts/prepare_dataset.py --category {catalog['category']} "
        f"--k-core {args.k_core}\n"
        f"  python -m genrec.trainers.rqkmeans_trainer config/tokenizer/rqkmeans.gin "
        f"--category {catalog['category']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
