"""STATIC catalog index builder (pure NumPy).

The STATIC (Sparse Transition-Accelerated Trie Index) representation turns a
catalog of semantic IDs (a prefix tree) into flat, accelerator-friendly tensors:
a dense "hot head" lookup for the first few codewords and a CSR "sparse tail"
for the deeper, high-cardinality layers.
"""

from __future__ import annotations

import gc

import numpy as np


def build_catalog_sids(
    catalog_codes: np.ndarray,
    codebook_size: int,
    sem_id_dim: int | None = None,
) -> np.ndarray:
    """Offset-encode raw catalog codes into sorted, unique semantic IDs.

    GenRec represents an item as ``sem_id_dim`` codebook codes. Models consume
    the offset-encoded form ``token = code + codebook_idx * codebook_size + 1``
    (token 0 is reserved for padding). ``build_static_index`` requires the SID
    array to be **sorted**; duplicate items collapse to a single trie path.

    Args:
        catalog_codes: Raw codebook codes for every catalog item.
            Shape ``(N, sem_id_dim)`` with values in ``[0, codebook_size)``.
        codebook_size: Number of codes per codebook (``C``).
        sem_id_dim: Expected SID length. Inferred from ``catalog_codes`` when
            ``None``; otherwise validated.

    Returns:
        Sorted, de-duplicated offset-encoded SIDs of shape ``(M, sem_id_dim)``
        and dtype ``int64``.
    """
    codes = np.asarray(catalog_codes)
    if codes.ndim != 2:
        raise ValueError(f"catalog_codes must be rank 2, got shape {codes.shape}")
    n, dim = codes.shape
    if sem_id_dim is not None and dim != sem_id_dim:
        raise ValueError(
            f"catalog_codes has SID length {dim} but sem_id_dim={sem_id_dim}"
        )
    if n == 0:
        raise ValueError("catalog_codes must contain at least one item")
    if codes.min() < 0 or codes.max() >= codebook_size:
        raise ValueError(
            f"catalog codes must lie in [0, {codebook_size}); got "
            f"[{int(codes.min())}, {int(codes.max())}]"
        )

    offsets = (np.arange(dim, dtype=np.int64) * codebook_size + 1)
    sids = codes.astype(np.int64) + offsets[None, :]

    # Sort lexicographically and drop duplicate items (identical SID rows).
    sids = np.unique(sids, axis=0)
    return sids


def build_static_index(
    fresh_sids: np.ndarray,
    vocab_size: int = 2048,
    dense_lookup_layers: int = 2,
) -> tuple[np.ndarray, np.ndarray, tuple[int, ...], np.ndarray, np.ndarray, np.ndarray]:
    """Constructs a STATIC index from Semantic IDs.

    Transforms a prefix tree (trie) into a static, accelerator-compatible
    representation using a hybrid approach: a ``dense_lookup_layers``-dimensional
    dense lookup table for the initial "hot" layers, and a Compressed Sparse Row
    (CSR) matrix for the high-cardinality "sparse tail".

    Args:
        fresh_sids: Sorted array of Semantic IDs of shape ``(N, L)``.
        vocab_size: The model's token vocabulary size (``V``).
        dense_lookup_layers: Number of initial layers handled with dense lookups.

    Returns:
        ``(packed_csr, indptr, layer_max_branches, start_mask, dense_mask,
        dense_states)``.
    """
    fresh_sids = np.asarray(fresh_sids)
    if fresh_sids.ndim != 2:
        raise ValueError(f"fresh_sids must be rank 2, got shape {fresh_sids.shape}")
    n, length = fresh_sids.shape
    if n == 0:
        raise ValueError("fresh_sids must contain at least one Semantic ID")
    if length < 2:
        raise ValueError("STATIC decoding requires Semantic IDs of length at least 2")
    if dense_lookup_layers not in (1, 2):
        raise ValueError(
            "GenRec's STATIC beam engine supports dense_lookup_layers 1 or 2; "
            f"got {dense_lookup_layers}"
        )
    if dense_lookup_layers >= length:
        raise ValueError(
            f"dense_lookup_layers ({dense_lookup_layers}) must be less than "
            f"the Semantic ID length L ({length})."
        )
    if vocab_size <= 0:
        raise ValueError(f"vocab_size must be positive, got {vocab_size}")
    if fresh_sids.min() < 0 or fresh_sids.max() >= vocab_size:
        raise ValueError(
            f"Semantic-ID tokens must lie in [0, {vocab_size}); got "
            f"[{int(fresh_sids.min())}, {int(fresh_sids.max())}]"
        )

    # --- 1. INITIAL LEVEL-0 MASK ---
    start_mask = np.zeros(vocab_size, dtype=bool)
    start_mask[np.unique(fresh_sids[:, 0])] = True

    # --- 2. VECTORIZED TRIE NODE IDENTIFICATION ---
    diff = fresh_sids[1:] != fresh_sids[:-1]
    first_diff = np.full(n - 1, length, dtype=np.int8)
    has_diff = diff.any(axis=1)
    first_diff[has_diff] = diff[has_diff].argmax(axis=1)

    is_new = np.zeros((n, length), dtype=bool)
    is_new[0, :] = True
    for depth in range(length):
        is_new[1:, depth] = first_diff <= depth

    # --- 3. STATE ID ASSIGNMENT ---
    state_ids = np.zeros((n, length - 1), dtype=np.int32)
    state_ids[:, 0] = fresh_sids[:, 0].astype(np.int32) + 1

    depth_id_ranges = []
    current_offset = vocab_size + 1

    for depth in range(1, length - 1):
        mask = is_new[:, depth]
        num_new = int(np.sum(mask))
        start_id = current_offset
        end_id = current_offset + num_new
        depth_id_ranges.append((start_id, end_id))
        state_ids[mask, depth] = np.arange(start_id, end_id, dtype=np.int32)
        state_ids[:, depth] = np.maximum.accumulate(state_ids[:, depth])
        current_offset += num_new

    num_states = current_offset

    # --- 4. EDGE COLLECTION ---
    all_parents, all_tokens, all_children = [], [], []
    for depth in range(1, length):
        mask = is_new[:, depth]
        parent_ids = state_ids[mask, depth - 1]
        token_ids = fresh_sids[mask, depth].astype(np.int32)
        child_ids = (
            state_ids[mask, depth]
            if depth < length - 1
            else np.zeros_like(parent_ids, dtype=np.int32)
        )
        all_parents.append(parent_ids)
        all_tokens.append(token_ids)
        all_children.append(child_ids)

    # --- 5. DENSE SPECIALIZATION ---
    dense_shape = tuple([vocab_size] * dense_lookup_layers)
    dense_mask = np.zeros(dense_shape, dtype=bool)
    dense_states = np.zeros(dense_shape, dtype=np.int32)
    indices = tuple(
        fresh_sids[:, i].astype(np.int32) for i in range(dense_lookup_layers)
    )
    final_dense_ids = state_ids[:, dense_lookup_layers - 1]
    dense_mask[indices] = True
    dense_states[indices] = final_dense_ids

    # --- 6. CSR CONSTRUCTION ---
    parents = np.concatenate(all_parents)
    tokens = np.concatenate(all_tokens)
    children = np.concatenate(all_children)

    del state_ids, is_new
    gc.collect()

    counts = np.bincount(parents, minlength=num_states)
    indptr = np.zeros(num_states + 1, dtype=np.int32)
    indptr[1:] = np.cumsum(counts)

    # --- 7. LAYER MAX BRANCHES ---
    layer_max_branches = [int(np.sum(start_mask))]
    l0_counts = counts[1 : vocab_size + 1]
    layer_max_branches.append(int(l0_counts.max()) if len(l0_counts) > 0 else 0)
    for (start_id, end_id) in depth_id_ranges:
        if start_id < len(counts):
            layer_counts = counts[start_id:end_id]
            layer_max_branches.append(
                int(layer_counts.max()) if len(layer_counts) > 0 else 0
            )
        else:
            layer_max_branches.append(0)
    while len(layer_max_branches) < length:
        layer_max_branches.append(1)

    # --- 8. FINAL PACKING ---
    raw_indices = np.concatenate(
        [tokens, np.full(vocab_size, vocab_size, dtype=np.int32)]
    )
    raw_data = np.concatenate([children, np.zeros(vocab_size, dtype=np.int32)])
    indptr = np.append(indptr, indptr[-1] + vocab_size)
    packed_csr = np.ascontiguousarray(np.vstack([raw_indices, raw_data]).T)

    return packed_csr, indptr, tuple(layer_max_branches), start_mask, dense_mask, dense_states
