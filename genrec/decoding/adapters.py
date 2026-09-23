"""Model adapters that drive the shared STATIC beam engine.

The upstream STATIC reference loop assumed a cacheless ``model(ids) -> (B*M, 1, V)``
interface. Real recommenders (TIGER's encoder-decoder T5 and the decoder-only
GPT-2) need encoder-once initialization, KV-cache prefill, per-step single-token
forwards, and cache reordering after every beam selection. Adapters own that
model-specific state so :func:`genrec.decoding.beam_engine.run` can stay generic.

State layout convention
-----------------------
The engine works on a flat ``(batch_size * beam_size, ...)`` layout. On the very
first (root) step the model is called with ``batch_size`` rows; :meth:`expand`
then broadcasts the resulting state to ``batch_size * beam_size`` rows. After
each beam selection the engine calls :meth:`reorder` with flat gather indices.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from genrec.modules.position import (
    build_simpos_bias,
    code_depth_ids,
    item_position_ids,
    t5_decoder_coords,
)


class BeamModelAdapter(ABC):
    """Interface between a concrete model and the shared beam engine."""

    @property
    @abstractmethod
    def start_token(self) -> int:
        """Token id used to seed decoding (BOS / decoder-start / pad)."""

    @abstractmethod
    def init_state(self, batch_size: int) -> None:
        """Prepare per-request state (e.g. run the encoder once)."""

    @abstractmethod
    def first_logits(self) -> torch.Tensor:
        """Return root-step next-token logits of shape ``(batch_size, V)``.

        Advances internal cache by one (the start token). Called once before
        :meth:`expand`.
        """

    @abstractmethod
    def expand(self, beam_size: int) -> None:
        """Broadcast internal state from ``B`` to ``B * beam_size`` rows."""

    @abstractmethod
    def step(self, last_tokens: torch.Tensor) -> torch.Tensor:
        """Feed one token per beam and return logits ``(B * beam_size, V)``.

        Args:
            last_tokens: ``(B * beam_size, 1)`` long tensor of the tokens chosen
                on the previous step.
        """

    @abstractmethod
    def reorder(self, flat_beam_idx: torch.Tensor) -> None:
        """Reorder internal cache rows by flat beam indices ``(B * beam_size,)``."""


class T5Adapter(BeamModelAdapter):
    """Adapter for the custom :class:`~genrec.modules.t5.T5ForConditionalGeneration`.

    Runs the encoder once, expands encoder hidden states and the decoder KV cache
    to beam width, and reuses the model's own ``_reorder_cache``.
    """

    def __init__(
        self,
        model,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        position_encoder=None,
    ):
        self.model = model
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.device = input_ids.device
        self._start_token = int(model.config.decoder_start_token_id)
        self.encoder_hidden = None
        self.enc_attention_mask = attention_mask
        self.past_key_values = None
        self._beam_size = 1
        # Optional SimPos state used to reproduce fixed biases during decoding.
        self.position_encoder = position_encoder
        # Cached encoder SimPos coordinates (fixed flattened padded slots).
        self._enc_item = None
        self._enc_depth = None

    def _is_simpos(self) -> bool:
        return self.position_encoder is not None and self.position_encoder.is_simpos

    def _encoder_simpos_coords(self):
        """Encoder key/query coords: fixed flattened padded slots p=r//K, d=r%K+1."""
        seq_len = self.input_ids.shape[1]
        k = self.position_encoder.sem_id_dim
        item = item_position_ids(seq_len, k, device=self.device)
        depth = code_depth_ids(seq_len, k, device=self.device)
        return item, depth

    def _decoder_query_coords(self, positions: torch.Tensor):
        """Decoder query coords with the target item fixed at max_item_positions-1."""
        target_slot = self.position_encoder.max_item_positions - 1
        return t5_decoder_coords(positions, self.position_encoder.sem_id_dim, target_slot)

    def _self_past_length(self) -> int:
        """Length of the decoder self-attention KV cache (0 before first step)."""
        if self.past_key_values is None:
            return 0
        self_kv = self.past_key_values[0][0]
        if self_kv is None:
            return 0
        return self_kv[0].shape[2]

    def _decoder_simpos_biases(self, query_position: int):
        """Build (decoder_self, cross) SimPos biases for one query position.

        ``query_position`` uses the past self-attention length so that cached
        stepwise logits match teacher-forced logits at every depth.
        """
        pos = torch.tensor([query_position], dtype=torch.long, device=self.device)
        q_item, q_depth = self._decoder_query_coords(pos)
        # Decoder self-attention keys span decoder positions 0..query_position.
        key_positions = torch.arange(query_position + 1, dtype=torch.long, device=self.device)
        k_item, k_depth = self._decoder_query_coords(key_positions)
        dec_self = self.position_encoder.simpos_bias(q_item, q_depth, k_item, k_depth)
        cross = self.position_encoder.simpos_bias(q_item, q_depth, self._enc_item, self._enc_depth)
        return dec_self, cross

    @property
    def start_token(self) -> int:
        return self._start_token

    def init_state(self, batch_size: int) -> None:
        encoder_self_simpos = None
        if self._is_simpos():
            self._enc_item, self._enc_depth = self._encoder_simpos_coords()
            encoder_self_simpos = self.position_encoder.simpos_bias(
                self._enc_item, self._enc_depth, self._enc_item, self._enc_depth
            )
        encoder_outputs = self.model.encoder(
            input_ids=self.input_ids,
            attention_mask=self.attention_mask,
            self_simpos_bias=encoder_self_simpos,
        )
        self.encoder_hidden = encoder_outputs[0]
        self.enc_attention_mask = self.attention_mask

    def first_logits(self) -> torch.Tensor:
        batch_size = self.encoder_hidden.shape[0]
        decoder_input_ids = torch.full(
            (batch_size, 1), self._start_token, dtype=torch.long, device=self.device
        )
        decoder_self_simpos = None
        cross_simpos = None
        if self._is_simpos():
            # Query position 0 uses the empty past self-attention length.
            decoder_self_simpos, cross_simpos = self._decoder_simpos_biases(self._self_past_length())
        out = self.model.forward(
            encoder_outputs=(self.encoder_hidden,),
            attention_mask=self.enc_attention_mask,
            decoder_input_ids=decoder_input_ids,
            use_cache=True,
            past_key_values=None,
            decoder_self_simpos_bias=decoder_self_simpos,
            cross_simpos_bias=cross_simpos,
        )
        self.past_key_values = out.past_key_values
        return out.logits[:, -1, :]

    def expand(self, beam_size: int) -> None:
        self._beam_size = beam_size
        b, s, d = self.encoder_hidden.shape
        self.encoder_hidden = (
            self.encoder_hidden.unsqueeze(1)
            .expand(-1, beam_size, -1, -1)
            .reshape(b * beam_size, s, d)
        )
        if self.enc_attention_mask is not None:
            self.enc_attention_mask = (
                self.enc_attention_mask.unsqueeze(1)
                .expand(-1, beam_size, -1)
                .reshape(b * beam_size, -1)
            )
        # Expand every cached key/value tensor along the batch dimension.
        expand_idx = torch.arange(b, device=self.device).repeat_interleave(beam_size)
        self.past_key_values = self.model._reorder_cache(self.past_key_values, expand_idx)

    def step(self, last_tokens: torch.Tensor) -> torch.Tensor:
        decoder_input_ids = last_tokens
        decoder_self_simpos = None
        cross_simpos = None
        if self._is_simpos():
            # Query offset = current decoder self-attention cache length, so the
            # stepwise cached query coincides with the teacher-forced position.
            decoder_self_simpos, cross_simpos = self._decoder_simpos_biases(self._self_past_length())
        out = self.model.forward(
            encoder_outputs=(self.encoder_hidden,),
            attention_mask=self.enc_attention_mask,
            decoder_input_ids=decoder_input_ids,
            use_cache=True,
            past_key_values=self.past_key_values,
            decoder_self_simpos_bias=decoder_self_simpos,
            cross_simpos_bias=cross_simpos,
        )
        self.past_key_values = out.past_key_values
        return out.logits[:, -1, :]

    def reorder(self, flat_beam_idx: torch.Tensor) -> None:
        self.past_key_values = self.model._reorder_cache(self.past_key_values, flat_beam_idx)


class GPT2Adapter(BeamModelAdapter):
    """Adapter for a HuggingFace ``GPT2LMHeadModel`` wrapped by ``genrec.models.GPT2``.

    Primes the KV cache with the history prompt, tracks explicit ``position_ids``
    (so left padding is handled consistently), and reorders the HF cache
    (legacy tuple or ``Cache`` object) after every beam selection.

    Args:
        model: HF ``GPT2LMHeadModel``.
        input_ids: ``(B, L)`` left-padded prompt.
        attention_mask: ``(B, L)`` prompt mask.
        position_encoder: Optional SimPos position state.
        prefill_forward: Optional callable
            ``(input_ids, attention_mask, position_ids) -> HF output`` used for
            the prompt pass only (``use_cache=True`` output expected). Lets a
            model run the ``Q = K = L`` prefill through a different attention
            kernel while single-token decode steps keep the dense SimPos mask
            path. ``None`` uses the model's own forward for both.
    """

    def __init__(
        self,
        model,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        position_encoder=None,
        prefill_forward=None,
    ):
        self.model = model  # HF GPT2LMHeadModel
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.device = input_ids.device
        self.past_key_values = None
        self.attn_mask = attention_mask
        self.next_position = None  # (B*beam, 1) position id for the next token
        self._prompt_last_logits = None
        # Optional SimPos position state. Generated target coordinates continue
        # after the real prompt token count.
        self.position_encoder = position_encoder
        # Full key-side mask-relative position ids (grown each step); used to
        # build the SimPos 4D additive attention mask during cached decoding.
        self.key_position_ids = None
        self.prefill_forward = prefill_forward

    def _is_simpos(self) -> bool:
        return self.position_encoder is not None and self.position_encoder.is_simpos

    def _simpos_mask(self, query_position_ids: torch.Tensor) -> torch.Tensor:
        """Build the 4D additive SimPos mask ``(B, 1, Q, K)`` for cached query tokens.

        Combines the fixed global SimPos bias with padding and causal masking,
        all derived from mask-relative absolute positions.
        """
        pe = self.position_encoder
        dtype = self.model.transformer.wte.weight.dtype
        neg_inf = torch.finfo(dtype).min
        k = pe.sem_id_dim
        key_pos = self.key_position_ids.to(torch.long)  # (B, K)
        key_item = key_pos // k
        key_depth = (key_pos % k) + 1
        q_pos = query_position_ids.to(torch.long)  # (B, Q)
        q_item = q_pos // k
        q_depth = (q_pos % k) + 1
        bias = build_simpos_bias(
            q_item,
            q_depth,
            key_item,
            key_depth,
            item_slope=pe.simpos_item_slope,
            depth_slope=pe.simpos_depth_slope,
            dtype=dtype,
        )
        pad = self.attn_mask.to(dtype=dtype)  # (B, K)
        total_len = pad.shape[1]
        bias = bias + ((1.0 - pad) * neg_inf).view(bias.shape[0], 1, 1, total_len)
        causal = key_pos.unsqueeze(1).unsqueeze(1) > q_pos.unsqueeze(1).unsqueeze(-1)
        bias = bias.masked_fill(causal, neg_inf)
        return bias

    @property
    def start_token(self) -> int:
        # GPT-2 is prompt-primed; there is no synthetic start token consumed by
        # the engine's first step. The first codeword comes from prompt logits.
        return 0

    @staticmethod
    def _position_ids(attention_mask: torch.Tensor) -> torch.Tensor:
        position_ids = attention_mask.cumsum(dim=-1) - 1
        return position_ids.masked_fill(attention_mask == 0, 0).clamp_min(0)

    def _model_forward(self, *, token_ids, query_position_ids=None, **kwargs):
        """Run GPT-2 with its native positions or an SimPos attention mask."""
        if self._is_simpos():
            kwargs.pop("attention_mask", None)
            kwargs["attention_mask"] = self._simpos_mask(query_position_ids)
        return self.model(input_ids=token_ids, **kwargs)

    def init_state(self, batch_size: int) -> None:
        position_ids = self._position_ids(self.attn_mask)
        if self._is_simpos():
            self.key_position_ids = position_ids
        if self.prefill_forward is not None:
            outputs = self.prefill_forward(self.input_ids, self.attn_mask, position_ids)
        else:
            outputs = self._model_forward(
                token_ids=self.input_ids,
                query_position_ids=position_ids,
                attention_mask=self.attn_mask,
                position_ids=position_ids,
                use_cache=True,
                return_dict=True,
            )
        self.past_key_values = outputs.past_key_values
        self._prompt_last_logits = outputs.logits[:, -1, :]
        # Next position id = number of real (unmasked) prompt tokens.
        self.next_position = self.attn_mask.sum(dim=-1, keepdim=True).long()

    def first_logits(self) -> torch.Tensor:
        return self._prompt_last_logits

    def expand(self, beam_size: int) -> None:
        b = self.input_ids.shape[0]
        expand_idx = torch.arange(b, device=self.device).repeat_interleave(beam_size)
        self.past_key_values = _reorder_hf_cache(self.past_key_values, expand_idx)
        self.attn_mask = self.attn_mask.index_select(0, expand_idx)
        self.next_position = self.next_position.index_select(0, expand_idx)
        if self.key_position_ids is not None:
            self.key_position_ids = self.key_position_ids.index_select(0, expand_idx)

    def step(self, last_tokens: torch.Tensor) -> torch.Tensor:
        # Extend the running attention mask by one real token.
        self.attn_mask = torch.cat([self.attn_mask, torch.ones_like(last_tokens)], dim=1)
        if self.key_position_ids is not None:
            # Grow the key position ids with the current query position.
            self.key_position_ids = torch.cat([self.key_position_ids, self.next_position], dim=1)
        outputs = self._model_forward(
            token_ids=last_tokens,
            query_position_ids=self.next_position,
            attention_mask=self.attn_mask,
            position_ids=self.next_position,
            past_key_values=self.past_key_values,
            use_cache=True,
            return_dict=True,
        )
        self.past_key_values = outputs.past_key_values
        self.next_position = self.next_position + 1
        return outputs.logits[:, -1, :]

    def reorder(self, flat_beam_idx: torch.Tensor) -> None:
        self.past_key_values = _reorder_hf_cache(self.past_key_values, flat_beam_idx)
        self.attn_mask = self.attn_mask.index_select(0, flat_beam_idx)
        self.next_position = self.next_position.index_select(0, flat_beam_idx)
        if self.key_position_ids is not None:
            self.key_position_ids = self.key_position_ids.index_select(0, flat_beam_idx)


def _reorder_hf_cache(past_key_values, beam_idx):
    """Reorder a HuggingFace KV cache along the batch dim.

    Supports both the legacy tuple-of-tuples format and modern ``Cache`` objects
    (which expose ``reorder_cache`` / ``index_select``-friendly internals).
    """
    if past_key_values is None:
        return None
    # Modern Cache object.
    if hasattr(past_key_values, "reorder_cache"):
        past_key_values.reorder_cache(beam_idx)
        return past_key_values
    if hasattr(past_key_values, "batch_select_indices"):
        past_key_values.batch_select_indices(beam_idx)
        return past_key_values
    # Legacy tuple format: tuple(layer) of tuple(key, value, ...).
    reordered = []
    for layer in past_key_values:
        reordered.append(
            tuple(t.index_select(0, beam_idx) if t is not None else None for t in layer)
        )
    return tuple(reordered)


__all__ = ["BeamModelAdapter", "T5Adapter", "GPT2Adapter"]
