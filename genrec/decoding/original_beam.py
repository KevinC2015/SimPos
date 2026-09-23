"""Original Tiger-style partition-constrained beam search (GenRec original).

This is **original GenRec code**, not adapted from the Apache-2.0
``static-constraint-decoding`` project. It implements the classic TIGER
decoding strategy: a fixed-length, vectorized beam search whose only structural
constraint is the per-position *codebook partition*. At decoding position
``step`` (0-indexed) the only admissible tokens are the offset-encoded codes of
codebook ``step`` (``step * codebook_size + 1 <= token < (step + 1) *
codebook_size + 1``; token 0 is reserved for padding).

Unlike the STATIC engine in :mod:`genrec.decoding.beam_engine`, this strategy
does not consult a catalog trie: every Cartesian combination of codebook codes
is reachable, so on a full Cartesian-product catalog both strategies explore the
same candidate set and, given identical logits, produce identical beams. It
drives any :class:`~genrec.decoding.adapters.BeamModelAdapter`, so it works
unchanged for TIGER's encoder-decoder T5 and the decoder-only GPT-2 (encoder
init, KV-cache prefill, per-step single-token forwards, cache reorder). Inactive
beams (when the partition offers fewer than ``beam_size`` roots) carry ``-inf``
score and have their decoded tokens clamped into the valid partition.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from genrec.decoding.adapters import BeamModelAdapter


def _gather_beams(x: torch.Tensor, beam_indices: torch.Tensor) -> torch.Tensor:
    """Gather per-batch beam rows.

    Args:
        x: ``(B, old_beam, ...)`` tensor.
        beam_indices: ``(B, new_beam)`` long indices into ``old_beam``.

    Returns:
        ``(B, new_beam, ...)`` gathered tensor.
    """
    batch_size, new_beam_size = beam_indices.shape
    view_shape = [batch_size, new_beam_size] + [1] * (x.dim() - 2)
    expand_shape = [batch_size, new_beam_size] + list(x.shape[2:])
    indices = beam_indices.view(view_shape).expand(expand_shape)
    return x.gather(1, indices)


def _partition_mask(
    vocab_size: int,
    codebook_size: int,
    step: int,
    sem_id_dim: int,
    device: torch.device,
) -> torch.Tensor:
    """Boolean ``(V,)`` mask selecting codebook ``step``'s offset-encoded tokens.

    Admissible tokens are ``[step*C + 1, (step+1)*C + 1)``. The final codebook
    index is clamped to ``sem_id_dim - 1`` for safety even though ``step`` never
    exceeds that here.
    """
    codebook_index = min(step, sem_id_dim - 1)
    lo = codebook_index * codebook_size + 1
    hi = lo + codebook_size
    mask = torch.zeros(vocab_size, dtype=torch.bool, device=device)
    hi = min(hi, vocab_size)
    mask[lo:hi] = True
    return mask


@torch.inference_mode()
def run(
    adapter: BeamModelAdapter,
    batch_size: int,
    beam_size: int,
    codebook_size: int,
    sem_id_dim: int,
    vocab_size: int,
    device: torch.device | str | None = None,
    tokens_per_beam: int | None = None,
) -> torch.Tensor:
    """Run Tiger-style partition-constrained beam search over an adapter.

    Args:
        adapter: Model-specific driver (owns encoder/cache state).
        batch_size: Number of independent requests (``B``).
        beam_size: Beams per request (``M``).
        codebook_size: Codes per codebook (``C``).
        sem_id_dim: Semantic-ID length (``L`` / ``D``).
        vocab_size: Model token vocabulary size (``V``).
        device: Target device; inferred from the root logits when ``None``.
        tokens_per_beam: Candidate tokens per beam during dense steps. Defaults
            to ``min(beam_size, codebook_size)``.

    Returns:
        Decoded token ids of shape ``(batch_size, beam_size, sem_id_dim)``.
    """
    if tokens_per_beam is None:
        tokens_per_beam = min(beam_size, codebook_size)
    tokens_per_beam = max(1, min(tokens_per_beam, codebook_size))

    neg_inf = -float("inf")

    # --- 1. ROOT STEP (codeword 0) ---
    adapter.init_state(batch_size)
    root_logits = adapter.first_logits()  # (B, V)
    if device is None:
        device = root_logits.device
    device = torch.device(device)

    root_logprobs = F.log_softmax(root_logits, dim=-1)
    step0_mask = _partition_mask(vocab_size, codebook_size, 0, sem_id_dim, device)
    masked_root = torch.where(
        step0_mask, root_logprobs, torch.tensor(neg_inf, device=device)
    )
    # Root top-k over the step-0 partition. Only up to ``codebook_size`` tokens
    # are admissible and ``topk`` can return at most ``vocab_size`` entries, so
    # request ``k = min(beam_size, vocab_size)`` and pad the remainder with
    # inactive (-inf score) beams. Those beams can never win a later selection
    # while any finite beam survives, and their tokens are clamped into the
    # valid partition below so the output stays range-valid.
    root_k = min(beam_size, vocab_size)
    top_logprobs, top_tokens = torch.topk(masked_root, root_k, dim=-1)
    if root_k < beam_size:
        pad = beam_size - root_k
        top_logprobs = F.pad(top_logprobs, (0, pad), value=neg_inf)
        top_tokens = F.pad(top_tokens, (0, pad), value=1)  # any valid slot

    token_buffer = torch.zeros(
        (batch_size, beam_size, sem_id_dim), dtype=torch.long, device=device
    )
    # Clamp inactive (-inf) beams to the valid step-0 partition so the output is
    # always range-valid; their -inf score keeps them from winning selections.
    lo0 = 1
    hi0 = codebook_size
    safe_top_tokens = top_tokens.clamp(min=lo0, max=hi0)
    token_buffer[:, :, 0] = safe_top_tokens
    current_token_scores = top_logprobs  # (B, M)

    # Expand model state to beam width for the autoregressive loop.
    adapter.expand(beam_size)

    # --- 2. AUTOREGRESSIVE LOOP (codewords 1..L-1) ---
    for step in range(1, sem_id_dim):
        flat_input_ids = safe_top_tokens.reshape(batch_size * beam_size, 1)
        flat_logits = adapter.step(flat_input_ids)  # (B*M, V)
        flat_logprobs = F.log_softmax(flat_logits, dim=-1)

        step_mask = _partition_mask(
            vocab_size, codebook_size, step, sem_id_dim, device
        )
        masked = torch.where(
            step_mask.unsqueeze(0), flat_logprobs, torch.tensor(neg_inf, device=device)
        )
        # Per-beam top-k over this codebook partition.
        cand_logprobs, cand_tokens = torch.topk(masked, tokens_per_beam, dim=-1)
        cand_logprobs = cand_logprobs.view(batch_size, beam_size, tokens_per_beam)
        cand_tokens = cand_tokens.view(batch_size, beam_size, tokens_per_beam)

        # Cumulative scores; inactive parent beams contribute -inf and stay dead.
        scores = current_token_scores.unsqueeze(2) + cand_logprobs
        flat_scores = scores.view(batch_size, beam_size * tokens_per_beam)
        top_scores, flat_top_indices = torch.topk(flat_scores, beam_size, dim=-1)

        top_beam_indices = flat_top_indices // tokens_per_beam  # parent beam
        flat_tokens = cand_tokens.reshape(batch_size, beam_size * tokens_per_beam)
        selected_tokens = torch.gather(flat_tokens, 1, flat_top_indices)  # (B, M)

        # Carry forward the surviving beams' prefixes, then append this codeword.
        token_buffer = _gather_beams(token_buffer, top_beam_indices)
        lo = step * codebook_size + 1
        hi = lo + codebook_size - 1
        safe_selected = selected_tokens.clamp(min=lo, max=hi)
        token_buffer[:, :, step] = safe_selected
        current_token_scores = top_scores
        safe_top_tokens = safe_selected

        # Reorder model KV cache to follow the selected beams. Batch ``b`` keeps
        # rows ``b*beam + top_beam_indices[b]`` in the flat (B*M) layout.
        batch_offset = (
            torch.arange(batch_size, device=device).unsqueeze(1) * beam_size
        )
        flat_beam_idx = (batch_offset + top_beam_indices).reshape(-1)
        adapter.reorder(flat_beam_idx)

    return token_buffer


__all__ = ["run", "_gather_beams"]
