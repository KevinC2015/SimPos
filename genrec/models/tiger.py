"""
TIGER: Recommender Systems with Generative Retrieval.

Uses HuggingFace T5ForConditionalGeneration directly (matching the reference
implementation). Items are represented as flat offset-encoded codebook tokens:
    token = code + codebook_idx * codebook_size + 1
(0 is reserved for padding.)

Reference:
    TIGER: https://arxiv.org/abs/2305.05065
"""

import torch
import torch.nn as nn
from genrec.modules.t5 import T5ForConditionalGeneration, T5Config
from genrec.modules.position import (
    SIMPOS_MODES,
    SimPosPositionEncoding,
    code_depth_ids,
    item_position_ids,
    t5_decoder_coords,
    validate_mode,
)
from genrec.decoding import (
    StaticConstraint,
    T5Adapter,
    run as static_run,
    original_run,
)
from typing import Dict, Any, Optional


class Tiger(nn.Module):
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.sem_id_dim = config.get("sem_id_dim", 3)
        self.vocab_size = config.get("vocab_size", 769)
        # Preserve the backbone default or replace it with fixed SimPos bias.
        self.position_encoding = validate_mode(config.get("position_encoding", "original"))
        self._simpos = self.position_encoding in SIMPOS_MODES
        # Fixed nonnegative global SimPos slopes (shared by all heads).
        self.simpos_item_slope = float(config.get("simpos_item_slope", 0.25))
        self.simpos_depth_slope = float(config.get("simpos_depth_slope", 0.05))

        t5config = T5Config(
            num_layers=config.get("num_layers", 4),
            num_decoder_layers=config.get("num_decoder_layers", 4),
            d_model=config.get("d_model", 128),
            d_ff=config.get("d_ff", 1024),
            num_heads=config.get("num_heads", 6),
            d_kv=config.get("d_kv", 64),
            dropout_rate=config.get("dropout_rate", 0.1),
            vocab_size=config.get("vocab_size", 769),
            pad_token_id=config.get("pad_token_id", 0),
            eos_token_id=config.get("eos_token_id", 0),
            decoder_start_token_id=config.get("pad_token_id", 0),
            feed_forward_proj=config.get("feed_forward_proj", "relu"),
            # SimPos replaces T5's learned relative attention bias.
            use_relative_attention_bias=not self._simpos,
        )
        self.model = T5ForConditionalGeneration(t5config)

        # Position state used to construct SimPos biases when selected.
        # Reserve one item slot after the history for the generated target.
        max_item_positions = config.get("max_item_positions", config.get("max_seq_len", 50) + 1)
        self.position_encoder = SimPosPositionEncoding(
            mode=self.position_encoding,
            sem_id_dim=self.sem_id_dim,
            max_item_positions=max_item_positions,
            simpos_item_slope=self.simpos_item_slope,
            simpos_depth_slope=self.simpos_depth_slope,
        )
        self.max_item_positions = max_item_positions

        # 'static' (default) constrains generation to the catalog trie;
        # 'original' uses the Tiger-style partition-constrained beam search.
        self.decoding_strategy = config.get("decoding_strategy", "static")
        self._constraint: Optional[StaticConstraint] = None
        # Codebook size for the 'original' partition-constrained strategy. May be
        # provided in config or inferred from vocab_size / sem_id_dim; refined
        # when set_catalog is called.
        cb = config.get("codebook_size")
        if cb is None:
            semantic_vocab = self.vocab_size - 1
            if semantic_vocab % self.sem_id_dim == 0:
                cb = semantic_vocab // self.sem_id_dim
        self.codebook_size: Optional[int] = cb

    def set_catalog(
        self,
        catalog_codes,
        codebook_size: int,
        d_dense: Optional[int] = None,
        device=None,
    ) -> None:
        """Build and attach the STATIC catalog index used by static decoding.

        Args:
            catalog_codes: ``(N, sem_id_dim)`` raw codebook codes for the full
                item catalog.
            codebook_size: Number of codes per codebook.
            d_dense: Number of dense "hot head" layers (auto when ``None``).
            device: Device for the index tensors (defaults to model device).
        """
        if device is None:
            device = next(self.parameters()).device
        self.codebook_size = codebook_size
        self._constraint = StaticConstraint.from_catalog(
            catalog_codes,
            codebook_size=codebook_size,
            vocab_size=self.vocab_size,
            sem_id_dim=self.sem_id_dim,
            d_dense=d_dense,
            device=device,
        )

    @property
    def num_parameters(self):
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        emb = sum(
            p.numel() for p in self.model.get_input_embeddings().parameters() if p.requires_grad
        )
        return total, emb

    def forward(self, input_ids, attention_mask=None, labels=None):
        if self._simpos:
            return self._simpos_forward(input_ids, attention_mask, labels)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        return outputs.loss, outputs.logits

    # ------------------------------------------------------------------ SimPos
    def _encoder_coords(self, seq_len, device):
        """Fixed flattened padded-slot coords for the encoder (p=r//K, d=r%K+1)."""
        item = item_position_ids(seq_len, self.sem_id_dim, device=device)
        depth = code_depth_ids(seq_len, self.sem_id_dim, device=device)
        return item, depth

    def _decoder_coords(self, positions, device):
        """Decoder query coords: target item fixed at max_item_positions-1."""
        target_slot = self.max_item_positions - 1
        return t5_decoder_coords(positions.to(device=device), self.sem_id_dim, target_slot)

    def _simpos_forward(self, input_ids, attention_mask, labels):
        """Teacher-forced forward with fixed SimPos attention bias.

        SimPos does not modify embeddings; it adds a fixed additive bias to the
        encoder self-, decoder self-, and decoder cross-attention scores.
        Padding is excluded by the existing attention mask.
        """
        device = input_ids.device
        batch_size, seq_len = input_ids.shape

        enc_item, enc_depth = self._encoder_coords(seq_len, device)
        # Encoder self-attention: keys and queries are the same encoder slots.
        enc_self = self.position_encoder.simpos_bias(enc_item, enc_depth, enc_item, enc_depth)

        decoder_input_ids = self.model._shift_right(labels)
        K = decoder_input_ids.shape[1]
        dec_positions = torch.arange(K, dtype=torch.long, device=device)
        dec_item, dec_depth = self._decoder_coords(dec_positions, device)
        # Decoder self-attention (causal): query and key are decoder positions.
        dec_self = self.position_encoder.simpos_bias(dec_item, dec_depth, dec_item, dec_depth)
        # Cross-attention: decoder queries attend encoder keys.
        cross = self.position_encoder.simpos_bias(dec_item, dec_depth, enc_item, enc_depth)

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            encoder_self_simpos_bias=enc_self,
            decoder_self_simpos_bias=dec_self,
            cross_simpos_bias=cross,
        )
        return outputs.loss, outputs.logits

    def generate(self, input_ids, attention_mask=None, num_beams=20):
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

    def _static_generate(self, input_ids, attention_mask, num_beams):
        """STATIC constrained beam search via the shared engine.

        Returns the standard ``[B*num_beams, sem_id_dim+1]`` layout:
        a leading decoder-start token followed by the semantic ID.
        """
        constraint = self._constraint
        if constraint.device != input_ids.device:
            constraint = constraint.to(input_ids.device)
            self._constraint = constraint
        batch_size = input_ids.shape[0]
        adapter = T5Adapter(
            self.model, input_ids, attention_mask, position_encoder=self.position_encoder
        )
        decoded = static_run(adapter, constraint, batch_size, num_beams)
        # decoded: (B, beam, sem_id_dim) -> (B*beam, sem_id_dim)
        flat = decoded.reshape(batch_size * num_beams, self.sem_id_dim)
        start = flat.new_full((flat.shape[0], 1), self.model.config.decoder_start_token_id)
        return torch.cat([start, flat], dim=1)

    def _original_generate(self, input_ids, attention_mask, num_beams):
        """Tiger-style partition-constrained beam search via the shared engine.

        Uses the same ``T5Adapter`` as the STATIC path but applies only the
        per-position codebook partition constraint (no catalog trie). Returns
        the ``[B*num_beams, sem_id_dim+1]`` layout: a leading decoder-start
        token followed by the semantic ID.
        """
        if self.codebook_size is None:
            raise RuntimeError(
                "decoding_strategy='original' requires codebook_size. Provide it in "
                "the model config, or call set_catalog(..., codebook_size=...)."
            )
        batch_size = input_ids.shape[0]
        adapter = T5Adapter(
            self.model, input_ids, attention_mask, position_encoder=self.position_encoder
        )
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
        start = flat.new_full((flat.shape[0], 1), self.model.config.decoder_start_token_id)
        return torch.cat([start, flat], dim=1)
