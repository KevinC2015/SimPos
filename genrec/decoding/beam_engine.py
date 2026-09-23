from __future__ import annotations

import torch
import torch.nn.functional as F

from genrec.decoding.adapters import BeamModelAdapter
from genrec.decoding.constraints import StaticConstraint


def _gather_beams(x: torch.Tensor, beam_indices: torch.Tensor) -> torch.Tensor:
    """Gather per-batch beam data. ``x``: ``(B, old_beam, ...)``; returns ``(B, new_beam, ...)``."""
    batch_size, new_beam_size = beam_indices.shape
    view_shape = [batch_size, new_beam_size] + [1] * (x.dim() - 2)
    expand_shape = [batch_size, new_beam_size] + list(x.shape[2:])
    indices = beam_indices.view(view_shape).expand(expand_shape)
    return x.gather(1, indices)


def generate_and_apply_logprobs_mask(
    flat_logprobs: torch.Tensor,
    flat_states: torch.Tensor,
    packed_csr: torch.Tensor,
    csr_indptr: torch.Tensor,
    limit: int,
    vocab_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized sparse candidate extraction from the STATIC CSR matrix.

    Returns ``(candidate_logprobs, candidate_token_ids, candidate_next_states)``,
    each of shape ``(B * beam, K)`` where ``K = limit``.
    """
    starts = csr_indptr[flat_states.long()]
    actual_lens = csr_indptr[flat_states.long() + 1] - starts

    offsets = torch.arange(limit, device=device)
    gather_indices = starts.unsqueeze(1) + offsets.unsqueeze(0)

    max_idx = packed_csr.size(0) - 1
    safe_gather_indices = gather_indices.clamp(max=max_idx)

    gathered_vals = packed_csr[safe_gather_indices]
    candidate_token_ids = gathered_vals[..., 0]
    candidate_next_states = gathered_vals[..., 1]

    valid_mask = offsets.unsqueeze(0) < actual_lens.unsqueeze(1)

    safe_token_ids = candidate_token_ids.long().clamp(max=vocab_size - 1)
    candidate_logprobs = flat_logprobs.gather(1, safe_token_ids)
    candidate_logprobs = torch.where(
        valid_mask, candidate_logprobs, torch.tensor(-float("inf"), device=device)
    )
    return candidate_logprobs, candidate_token_ids, candidate_next_states


@torch.inference_mode()
def run(
    adapter: BeamModelAdapter,
    constraint: StaticConstraint,
    batch_size: int,
    beam_size: int,
    tokens_per_beam: int | None = None,
) -> torch.Tensor:
    """Run STATIC constrained beam search over any :class:`BeamModelAdapter`.

    Args:
        adapter: Model-specific driver (owns encoder/cache state).
        constraint: STATIC index tensors (must be on ``adapter``'s device).
        batch_size: Number of independent requests (``B``).
        beam_size: Beams per request (``M``).
        tokens_per_beam: Candidate tokens per beam during dense steps. Defaults
            to ``beam_size``.

    Returns:
        Decoded token ids of shape ``(batch_size, beam_size, sem_id_dim)``.
    """
    device = constraint.device
    vocab_size = constraint.vocab_size
    sem_id_dim = constraint.sem_id_dim
    d_dense = constraint.d_dense
    max_branch_factors = constraint.layer_max_branches
    if tokens_per_beam is None:
        tokens_per_beam = beam_size

    packed_csr = constraint.packed_csr
    csr_indptr = constraint.indptr
    start_mask = constraint.start_mask
    dense_mask = constraint.dense_mask
    dense_states = constraint.dense_states

    # --- 1. ROOT STEP (codeword 0) ---
    adapter.init_state(batch_size)
    root_logits = adapter.first_logits()  # (B, V)
    raw_logprobs = F.log_softmax(root_logits, dim=-1)
    initial_logprobs = torch.where(
        start_mask, raw_logprobs, torch.tensor(-float("inf"), device=device)
    )
    top_logprobs, top_tokens = torch.topk(initial_logprobs, beam_size, dim=-1)

    token_buffer = torch.zeros(
        (batch_size, beam_size, sem_id_dim), dtype=torch.long, device=device
    )
    token_buffer[:, :, 0] = top_tokens

    # Level-0 token T maps to trie state id T + 1.
    current_transition_states = top_tokens + 1
    current_token_scores = top_logprobs

    # Expand model state to beam width for the autoregressive loop.
    adapter.expand(beam_size)

    # --- 2. AUTOREGRESSIVE LOOP (codewords 1..L-1) ---
    for step in range(sem_id_dim - 1):
        flat_input_ids = top_tokens.reshape(batch_size * beam_size, 1)
        flat_logits = adapter.step(flat_input_ids)  # (B*M, V)
        flat_logprobs = F.log_softmax(flat_logits, dim=-1)
        flat_states = current_transition_states.reshape(batch_size * beam_size)

        if step < d_dense - 1:
            # Dense "hot head" specialization (valid for d_dense == 2).
            parent_tokens = (flat_states - 1).long()
            masks = dense_mask[parent_tokens]
            flat_logprobs = torch.where(
                masks, flat_logprobs, torch.tensor(-float("inf"), device=device)
            )
            topk_logprobs, topk_indices = torch.topk(
                flat_logprobs, tokens_per_beam, dim=-1
            )
            next_state_candidates = dense_states[
                parent_tokens.unsqueeze(1), topk_indices.long()
            ]
            limit = tokens_per_beam
            candidates_logprobs = topk_logprobs
            candidates_indices = topk_indices
            candidates_states = next_state_candidates
        else:
            # Sparse CSR burst read.
            limit = max_branch_factors[step + 1]
            candidates_logprobs, candidates_indices, candidates_states = (
                generate_and_apply_logprobs_mask(
                    flat_logprobs,
                    flat_states,
                    packed_csr,
                    csr_indptr,
                    limit,
                    vocab_size,
                    device,
                )
            )

        scores = current_token_scores.unsqueeze(2) + candidates_logprobs.view(
            batch_size, beam_size, limit
        )
        flat_scores = scores.view(batch_size, beam_size * limit)
        top_scores, flat_top_indices = torch.topk(flat_scores, beam_size, dim=-1)

        top_beam_indices = flat_top_indices // limit
        flat_tokens = candidates_indices.view(batch_size, beam_size * limit)
        flat_next_states = candidates_states.view(batch_size, beam_size * limit)

        top_tokens = _gather_beams(flat_tokens, flat_top_indices)
        current_transition_states = _gather_beams(flat_next_states, flat_top_indices)

        token_buffer = _gather_beams(token_buffer, top_beam_indices)
        token_buffer[:, :, step + 1] = top_tokens
        current_token_scores = top_scores

        # Reorder model KV cache to follow the selected beams (flat indexing:
        # batch b keeps rows b*beam + top_beam_indices[b]).
        batch_offset = (
            torch.arange(batch_size, device=device).unsqueeze(1) * beam_size
        )
        flat_beam_idx = (batch_offset + top_beam_indices).reshape(-1)
        adapter.reorder(flat_beam_idx)

    return token_buffer


__all__ = ["run", "_gather_beams", "generate_and_apply_logprobs_mask"]
