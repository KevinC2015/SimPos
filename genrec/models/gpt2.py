"""GPT-2-based generative recommender.

This model follows TIGER's semantic-ID formulation while replacing its T5
encoder-decoder with a decoder-only GPT-2 backbone. History and target items
are represented as flat, offset-encoded codebook tokens::

    token = code + codebook_index * codebook_size + 1

Token 0 is reserved for padding. During training, target semantic IDs are
appended to the history and optimized with causal language-model loss. During
generation, GPT-2 autoregressively predicts one token per semantic-ID
codebook.
"""

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
from transformers import GPT2Config, GPT2LMHeadModel

from genrec.modules.position import (
    SIMPOS_MODES,
    SimPosPositionEncoding,
    build_simpos_bias,
    validate_mode,
)


class GPT2(nn.Module):
    """Decoder-only semantic-ID recommender with a TIGER-compatible API.

    The constructor accepts both RPG-style GPT-2 names (``n_embd``,
    ``n_layer``, ``n_head``, ``n_inner``) and their TIGER counterparts
    (``d_model``, ``num_layers``, ``num_heads``, ``d_ff``).

    Args:
        config: Model configuration dictionary. Important options are
            ``vocab_size``, ``sem_id_dim``, ``codebook_size``, ``n_embd``,
            ``n_layer``, ``n_head``, ``n_inner``, and ``n_positions``.
            ``decoding_strategy`` accepts ``"static"`` (default, catalog trie)
            or ``"original"`` (partition-constrained Tiger-style beam search).
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__()

        vocab_size = config.get("vocab_size", 769)
        self.sem_id_dim = config.get("sem_id_dim", 3)
        self.pad_token_id = config.get("pad_token_id", 0)
        self.decoder_start_token_id = config.get("decoder_start_token_id", self.pad_token_id)

        if self.sem_id_dim <= 0:
            raise ValueError("sem_id_dim must be positive")

        n_embd = config.get("n_embd", config.get("d_model", 128))
        n_head = config.get("n_head", config.get("num_heads", 4))
        if n_embd % n_head != 0:
            raise ValueError(f"n_embd ({n_embd}) must be divisible by n_head ({n_head})")

        codebook_size = config.get("codebook_size")
        semantic_vocab_size = vocab_size - 1  # padding occupies token 0
        if codebook_size is None and semantic_vocab_size % self.sem_id_dim == 0:
            codebook_size = semantic_vocab_size // self.sem_id_dim
        if codebook_size is not None:
            required_vocab_size = self.sem_id_dim * codebook_size + 1
            if required_vocab_size > vocab_size:
                raise ValueError(
                    "vocab_size is too small for sem_id_dim * codebook_size + padding: "
                    f"expected at least {required_vocab_size}, got {vocab_size}"
                )
        self.codebook_size: Optional[int] = codebook_size

        # Preserve learned absolute positions or replace them with fixed SimPos.
        self.position_encoding = validate_mode(config.get("position_encoding", "original"))
        self._simpos = self.position_encoding in SIMPOS_MODES
        self.simpos_item_slope = float(config.get("simpos_item_slope", 0.25))
        self.simpos_depth_slope = float(config.get("simpos_depth_slope", 0.05))

        gpt2_config = GPT2Config(
            vocab_size=vocab_size,
            n_positions=config.get("n_positions", config.get("max_position_embeddings", 1024)),
            n_embd=n_embd,
            n_layer=config.get("n_layer", config.get("num_layers", 4)),
            n_head=n_head,
            n_inner=config.get("n_inner", config.get("d_ff", 1024)),
            activation_function=config.get("activation_function", "gelu_new"),
            resid_pdrop=config.get("resid_pdrop", config.get("dropout_rate", 0.1)),
            embd_pdrop=config.get("embd_pdrop", config.get("dropout_rate", 0.1)),
            attn_pdrop=config.get("attn_pdrop", config.get("dropout_rate", 0.1)),
            layer_norm_epsilon=config.get("layer_norm_epsilon", 1e-5),
            initializer_range=config.get("initializer_range", 0.02),
            pad_token_id=self.pad_token_id,
            bos_token_id=self.decoder_start_token_id,
            eos_token_id=config.get("eos_token_id"),
            tie_word_embeddings=config.get("tie_word_embeddings", True),
            # SimPos injects a custom additive 4D attention mask, which requires
            # the deterministic eager attention path (SDPA/FA ignore custom
            # additive biases the same way).
            attn_implementation="eager" if self._simpos else None,
        )
        self.model = GPT2LMHeadModel(gpt2_config)
        self.vocab_size = vocab_size

        # Position state used to construct SimPos biases when selected.
        max_item_positions = config.get("max_item_positions", config.get("max_seq_len", 50) + 1)
        self.position_encoder = SimPosPositionEncoding(
            mode=self.position_encoding,
            sem_id_dim=self.sem_id_dim,
            max_item_positions=max_item_positions,
            simpos_item_slope=self.simpos_item_slope,
            simpos_depth_slope=self.simpos_depth_slope,
        )
        if self._simpos:
            # Keep wpe for Hugging Face checkpoint compatibility, but zero and
            # freeze it so SimPos is the only position signal.
            with torch.no_grad():
                self.model.transformer.wpe.weight.zero_()
            self.model.transformer.wpe.weight.requires_grad_(False)

        # 'static' (default) constrains generation to the catalog trie;
        # 'original' uses the Tiger-style partition-constrained beam search.
        self.decoding_strategy = config.get("decoding_strategy", "static")
        self._constraint: Optional[Any] = None

    def set_catalog(
        self,
        catalog_codes,
        codebook_size: Optional[int] = None,
        d_dense: Optional[int] = None,
        device=None,
    ) -> None:
        """Build and attach the STATIC catalog index used by static decoding.

        Args:
            catalog_codes: ``(N, sem_id_dim)`` raw codebook codes for the full
                item catalog.
            codebook_size: Codes per codebook; falls back to ``self.codebook_size``.
            d_dense: Number of dense "hot head" layers (auto when ``None``).
            device: Device for the index tensors (defaults to model device).
        """
        from genrec.decoding import StaticConstraint

        if codebook_size is None:
            codebook_size = self.codebook_size
        if codebook_size is None:
            raise ValueError(
                "codebook_size is required to build the catalog index and could "
                "not be inferred from the model config."
            )
        if device is None:
            device = next(self.parameters()).device
        self._constraint = StaticConstraint.from_catalog(
            catalog_codes,
            codebook_size=codebook_size,
            vocab_size=self.vocab_size,
            sem_id_dim=self.sem_id_dim,
            d_dense=d_dense,
            device=device,
        )

    @property
    def num_parameters(self) -> Tuple[int, int]:
        """Return total trainable and input-embedding parameter counts."""
        total = sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
        embeddings = sum(
            parameter.numel()
            for parameter in self.model.get_input_embeddings().parameters()
            if parameter.requires_grad
        )
        return total, embeddings

    def _attention_mask(
        self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor]
    ) -> torch.Tensor:
        if attention_mask is None:
            attention_mask = input_ids.ne(self.pad_token_id)
        if attention_mask.shape != input_ids.shape:
            raise ValueError(
                "attention_mask must have the same shape as input_ids, got "
                f"{tuple(attention_mask.shape)} and {tuple(input_ids.shape)}"
            )
        return attention_mask.to(device=input_ids.device, dtype=torch.long)

    @staticmethod
    def _position_ids(attention_mask: torch.Tensor) -> torch.Tensor:
        """Build position IDs that are invariant to left padding."""
        position_ids = attention_mask.cumsum(dim=-1) - 1
        return position_ids.masked_fill(attention_mask == 0, 0).clamp_min(0)

    def _validate_sequence_length(self, sequence_length: int) -> None:
        max_positions = self.model.config.n_positions
        if sequence_length > max_positions:
            raise ValueError(
                f"Sequence length {sequence_length} exceeds GPT-2 n_positions={max_positions}"
            )

    def _run_backbone(self, *, input_ids, position_ids, **kwargs):
        """Run GPT-2 with native positions or a fixed SimPos attention mask."""
        if self._simpos:
            attention_mask = kwargs.pop("attention_mask")
            kwargs["attention_mask"] = self._simpos_attention_mask(
                attention_mask, position_ids, query_len=input_ids.shape[1]
            )
        return self.model(input_ids=input_ids, position_ids=position_ids, **kwargs)

    def _simpos_attention_mask(
        self,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        query_len: int,
    ) -> torch.Tensor:
        """Build the 4D additive mask ``[B, 1, query_len, K]`` for SimPos GPT-2.

        Combines the fixed global SimPos bias with padding masking and causal
        masking. GPT semantic coordinates are mask-relative: ``pos`` is the
        mask-relative absolute token index (``cumsum(mask) - 1``), from which
        ``p = pos // K`` and ``d = (pos % K) + 1`` are derived. The rightmost
        ``query_len`` rows are selected so that both full-sequence training and
        single-token cached decoding produce identical bias for a given query.
        """
        dtype = self.model.transformer.wte.weight.dtype
        neg_inf = torch.finfo(dtype).min
        k = self.sem_id_dim
        # Full key coordinates (over the entire sequence seen so far).
        key_pos = position_ids.to(torch.long)  # (B, K)
        key_item = key_pos // k
        key_depth = (key_pos % k) + 1
        # Query coordinates are the last ``query_len`` positions.
        q_item = key_item[:, -query_len:]
        q_depth = key_depth[:, -query_len:]
        # Fixed SimPos bias (B, 1, query_len, K), same for all heads.
        bias = build_simpos_bias(
            q_item,
            q_depth,
            key_item,
            key_depth,
            item_slope=self.simpos_item_slope,
            depth_slope=self.simpos_depth_slope,
            dtype=dtype,
        )
        total_len = attention_mask.shape[1]
        # Padding: mask out keys that are padding (0 in the 2D attention mask).
        pad = attention_mask.to(dtype=dtype)  # (B, K)
        pad_add = (1.0 - pad) * neg_inf
        bias = bias + pad_add.view(bias.shape[0], 1, 1, total_len)
        # Causal: query at absolute row r attends keys j <= r. Query rows are the
        # last ``query_len`` absolute positions.
        q_abs = torch.arange(total_len - query_len, total_len, device=attention_mask.device).view(
            1, 1, query_len, 1
        )
        k_abs = torch.arange(total_len, device=attention_mask.device).view(1, 1, 1, total_len)
        causal = k_abs > q_abs  # True where a key is in the future
        bias = bias.masked_fill(causal, neg_inf)
        return bias

    def _build_causal_inputs(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Append the teacher-forced target to the history for causal LM training.

        Returns ``(causal_input_ids, causal_attention_mask, causal_labels)`` where
        history positions carry ``-100`` labels and ``-100`` target entries are
        replaced by the pad token in the inputs.
        """
        if labels.ndim != 2:
            raise ValueError(f"labels must be rank 2, got shape {tuple(labels.shape)}")
        if labels.shape[0] != input_ids.shape[0]:
            raise ValueError("labels and input_ids must have the same batch size")
        if labels.shape[1] == 0:
            raise ValueError("labels must contain at least one target token")

        labels = labels.to(device=input_ids.device, dtype=torch.long)
        target_attention_mask = labels.ne(-100).long()
        target_input_ids = labels.masked_fill(labels == -100, self.pad_token_id)

        causal_input_ids = torch.cat((input_ids, target_input_ids), dim=1)
        causal_attention_mask = torch.cat((attention_mask, target_attention_mask), dim=1)
        ignored_history = torch.full_like(input_ids, -100)
        causal_labels = torch.cat((ignored_history, labels), dim=1)
        self._validate_sequence_length(causal_input_ids.shape[1])
        return causal_input_ids, causal_attention_mask, causal_labels

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        """Compute causal semantic-ID loss and logits.

        ``input_ids`` contains the flattened semantic-ID history and ``labels``
        contains the next item's semantic IDs. With labels, the returned logits
        have shape ``[batch, target_length, vocab_size]`` and align with each
        target token. Without labels, logits cover the input sequence.
        """
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must be rank 2, got shape {tuple(input_ids.shape)}")
        if input_ids.shape[1] == 0:
            raise ValueError("input_ids must contain at least one position")

        attention_mask = self._attention_mask(input_ids, attention_mask)

        if labels is None:
            self._validate_sequence_length(input_ids.shape[1])
            outputs = self._run_backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=self._position_ids(attention_mask),
                return_dict=True,
            )
            return None, outputs.logits

        causal_input_ids, causal_attention_mask, causal_labels = self._build_causal_inputs(
            input_ids, attention_mask, labels
        )

        outputs = self._run_backbone(
            input_ids=causal_input_ids,
            attention_mask=causal_attention_mask,
            position_ids=self._position_ids(causal_attention_mask),
            labels=causal_labels,
            return_dict=True,
        )

        # A causal model predicts token t from the logits at position t - 1.
        prediction_start = input_ids.shape[1] - 1
        prediction_end = prediction_start + labels.shape[1]
        target_logits = outputs.logits[:, prediction_start:prediction_end, :]
        return outputs.loss, target_logits

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        num_beams: int = 20,
    ) -> torch.Tensor:
        """Generate one semantic ID per beam.

        The output matches :class:`genrec.models.tiger.Tiger`: it has shape
        ``[batch * num_beams, sem_id_dim + 1]`` and begins with a synthetic
        decoder-start token. This lets Tiger evaluation code remove the first
        token and reshape predictions without modification.
        """
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must be rank 2, got shape {tuple(input_ids.shape)}")
        if input_ids.shape[1] == 0:
            raise ValueError("input_ids must contain at least one position")
        if num_beams <= 0:
            raise ValueError("num_beams must be positive")

        attention_mask = self._attention_mask(input_ids, attention_mask)
        self._validate_sequence_length(input_ids.shape[1] + self.sem_id_dim)

        if self.decoding_strategy == "static":
            if self._constraint is None:
                raise RuntimeError(
                    "decoding_strategy='static' requires a catalog index. Call "
                    "model.set_catalog(catalog_codes, codebook_size) once before "
                    "generate(), or set decoding_strategy='original'."
                )
            return self._static_generate(input_ids, attention_mask, num_beams)
        if self.decoding_strategy == "original":
            return self._original_generate(input_ids, attention_mask, num_beams)
        raise ValueError(
            f"Unknown decoding_strategy={self.decoding_strategy!r}; "
            "expected 'static' or 'original'."
        )

    def _make_adapter(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        """Build the beam-search adapter for the backbone (subclass hook)."""
        from genrec.decoding import GPT2Adapter

        return GPT2Adapter(
            self.model, input_ids, attention_mask, position_encoder=self.position_encoder
        )

    def _static_generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        num_beams: int,
    ) -> torch.Tensor:
        """STATIC constrained beam search via the shared engine.

        Returns the standard ``[B*num_beams, sem_id_dim+1]`` layout:
        a leading synthetic decoder-start token followed by the SID.
        """
        from genrec.decoding import run as static_run

        constraint = self._constraint
        if constraint.device != input_ids.device:
            constraint = constraint.to(input_ids.device)
            self._constraint = constraint
        batch_size = input_ids.shape[0]
        adapter = self._make_adapter(input_ids, attention_mask)
        decoded = static_run(adapter, constraint, batch_size, num_beams)
        flat = decoded.reshape(batch_size * num_beams, self.sem_id_dim)
        decoder_start = flat.new_full((flat.shape[0], 1), self.decoder_start_token_id)
        return torch.cat((decoder_start, flat), dim=1)

    def _original_generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        num_beams: int,
    ) -> torch.Tensor:
        """Tiger-style partition-constrained beam search via the shared engine.

        Applies only the per-position codebook partition constraint (no catalog
        trie), driving the decoder-only backbone through ``GPT2Adapter`` (which
        handles left padding via position ids). Returns the same
        ``[B*num_beams, sem_id_dim+1]`` layout as the other paths.
        """
        from genrec.decoding import original_run

        if self.codebook_size is None:
            raise RuntimeError(
                "decoding_strategy='original' requires codebook_size. Provide it in "
                "the model config, or call set_catalog(..., codebook_size=...)."
            )
        batch_size = input_ids.shape[0]
        adapter = self._make_adapter(input_ids, attention_mask)
        decoded = original_run(
            adapter,
            batch_size=batch_size,
            beam_size=num_beams,
            codebook_size=self.codebook_size,
            sem_id_dim=self.sem_id_dim,
            vocab_size=self.vocab_size,
            device=input_ids.device,
        )
        flat = decoded.reshape(batch_size * num_beams, self.sem_id_dim)
        decoder_start = flat.new_full((flat.shape[0], 1), self.decoder_start_token_id)
        return torch.cat((decoder_start, flat), dim=1)


GPT2Recommender = GPT2

__all__ = ["GPT2", "GPT2Recommender"]
