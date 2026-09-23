"""Shared trainer for the generative recommenders (TIGER and GPT-2).

Both backbones consume the same batches, so one loop serves both; pick one with
``train_recommender.model_type='tiger'`` or ``'gpt2'``.

Pipeline:
- Semantic IDs come from the dataset (see :class:`genrec.data.amazon.AmazonSeqDataset`,
  whose ``tokenizer`` selects RQ-VAE or RQ-KMeans).
- Codes are flattened with offset encoding: ``token = code + codebook_idx * codebook_size + 1``
  (0 is reserved for padding).
- TIGER is a HuggingFace T5 encoder-decoder; GPT-2 is a decoder-only backbone.
- Plain Adam (default) or a cosine schedule with linear warmup.
- Early stopping on validation Recall@10, with constrained beam search at eval time.

Usage:
    python -m genrec.trainers.recommender_trainer config/recommender/tiger.gin --category All_Beauty
"""

import os
import gin
import functools

import numpy as np
import torch

from genrec.models.tiger import Tiger
from genrec.modules.utils import get_run_category, parse_config, setup_logger
from genrec.data.schemas import SeqData
from genrec.trainers.trainer_utils import (
    save_run_results,
    set_seed,
    setup_wandb,
    wandb_finish,
    wandb_log,
)
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import Dict, List, Optional


def t5_collate(
    batch: List[SeqData],
    codebook_size: int = 256,
    sem_id_dim: int = 3,
    max_history_tokens: int = 60,  # max_seq_len * sem_id_dim (e.g. 20*3=60)
    pad_to_multiple: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    """Flatten ``SeqData`` samples into left-padded, offset-encoded token batches.

    Offset encoding makes the same code at different codebook depths a different
    token::

        token = code + codebook_index * codebook_size + 1   # 0 is padding

    Histories are left-padded, so the most recent item always ends the sequence.
    By default every batch is padded to ``max_history_tokens``; with
    ``pad_to_multiple=m`` it is padded to the batch maximum rounded up to a
    multiple of ``m`` (capped at ``max_history_tokens``), which removes padding the
    models never look at while keeping the number of distinct widths small for
    ``torch.compile``. The two layouts are mask-relative equivalent.

    Args:
        batch: Samples from a sequence dataset.
        codebook_size: Codes per codebook.
        sem_id_dim: Codes per item.
        max_history_tokens: Hard cap on history tokens, ``max_seq_len * sem_id_dim``.
        pad_to_multiple: Pad to this granularity instead of the global width.

    Returns:
        Dict with ``input_ids``, ``attention_mask`` (both ``[B, width]``),
        ``labels`` (offset-encoded targets) and ``raw_targets`` (unencoded), all
        ``torch.long``.

    Raises:
        ValueError: If ``pad_to_multiple`` is not positive, if a history length is
            not a multiple of ``sem_id_dim``, or if a target is not exactly
            ``sem_id_dim`` codes wide.
    """
    batch_size = len(batch)
    # Offset per codebook depth, applied by tiling across the flattened history.
    offsets = np.arange(sem_id_dim, dtype=np.int64) * codebook_size + 1

    histories = []
    for sample in batch:
        codes = np.asarray(sample.item_ids, dtype=np.int64)
        if codes.size % sem_id_dim:
            raise ValueError(
                f"history has {codes.size} codes, which is not a multiple of "
                f"sem_id_dim={sem_id_dim}"
            )
        if codes.size > max_history_tokens:
            # max_history_tokens is a multiple of sem_id_dim, so this drops whole
            # items and leaves every remaining code at its original depth.
            codes = codes[-max_history_tokens:]
        histories.append(codes + np.resize(offsets, codes.size))

    width = max_history_tokens
    if pad_to_multiple is not None:
        if pad_to_multiple <= 0:
            raise ValueError(f"pad_to_multiple must be positive, got {pad_to_multiple}")
        longest = max((codes.size for codes in histories), default=0)
        width = min(
            max_history_tokens,
            max(pad_to_multiple, -(-longest // pad_to_multiple) * pad_to_multiple),
        )

    input_ids = np.zeros((batch_size, width), dtype=np.int64)
    attention_mask = np.zeros((batch_size, width), dtype=np.int64)
    for row, codes in enumerate(histories):
        if codes.size:
            input_ids[row, width - codes.size :] = codes
            attention_mask[row, width - codes.size :] = 1

    raw_targets = np.asarray([sample.target_ids for sample in batch], dtype=np.int64)
    if raw_targets.shape[1:] != (sem_id_dim,):
        raise ValueError(
            f"targets must be {sem_id_dim} codes wide, got shape {raw_targets.shape}"
        )

    return {
        "input_ids": torch.from_numpy(input_ids),
        "attention_mask": torch.from_numpy(attention_mask),
        "labels": torch.from_numpy(raw_targets + offsets),
        "raw_targets": torch.from_numpy(raw_targets),
    }


def calculate_pos_index(preds, labels, maxk=20):
    """Mark where the ground-truth semantic ID first appears in the beam.

    Args:
        preds: ``[B, beam_size, sem_id_dim]`` generated semantic IDs, best first.
        labels: ``[B, sem_id_dim]`` offset-encoded target semantic IDs.
        maxk: Accepted for call-site symmetry; the beam width of ``preds`` governs.

    Returns:
        ``[B, beam_size]`` boolean matrix with at most one ``True`` per row, at the
        rank of the first exact match.
    """
    labels_expanded = labels.unsqueeze(1).expand_as(preds)  # (B, maxk, seq_len)
    match = (preds == labels_expanded).all(dim=-1)  # (B, maxk)
    first_match_mask = match.int().cumsum(dim=1) == 1
    return match & first_match_mask


def recall_at_k(pos_index, k):
    """Mean Recall@k: the fraction of rows whose target appears in the top k.

    Args:
        pos_index: ``[B, beam_size]`` boolean hit matrix from
            :func:`calculate_pos_index`.
        k: Ranking cutoff.
    """
    return pos_index[:, :k].sum(dim=1).float().mean().item()


def ndcg_at_k(pos_index, k):
    """Mean NDCG@k for a single relevant item per row.

    With one ground-truth item the ideal DCG is 1, so NDCG reduces to
    ``1 / log2(rank + 1)`` at the hit position and 0 when there is no hit.

    Args:
        pos_index: ``[B, beam_size]`` boolean hit matrix from
            :func:`calculate_pos_index`.
        k: Ranking cutoff.
    """
    ranks = torch.arange(1, pos_index.shape[-1] + 1).float()
    dcg = 1.0 / torch.log2(ranks + 1)
    dcg = torch.where(pos_index, dcg, torch.tensor(0.0))
    return dcg[:, :k].sum(dim=1).mean().item()


#: Recommender backbones this trainer can build.
SUPPORTED_MODEL_TYPES = ("tiger", "gpt2")


def build_recommender(model_type, model_config):
    """Construct a TIGER or GPT-2 recommender from the shared model config.

    Args:
        model_type: One of :data:`SUPPORTED_MODEL_TYPES`.
        model_config: Shared architecture/vocabulary dict built by :func:`train`.

    Raises:
        ValueError: If ``model_type`` is not a supported backbone.
    """
    model_type = str(model_type).lower()
    if model_type == "tiger":
        return Tiger(model_config)
    if model_type == "gpt2":
        from genrec.models.gpt2 import GPT2

        return GPT2(model_config)
    raise ValueError(
        f"Unknown model_type={model_type!r}; expected one of {SUPPORTED_MODEL_TYPES}."
    )


@gin.configurable
def train_recommender(
    epochs=200,
    batch_size=256,
    infer_batch_size=96,
    learning_rate=1e-4,
    weight_decay=0.0,
    bf16=True,
    dataset_folder="dataset/amazon2023",
    save_dir_root="out/recommender/",
    dataset=None,
    wandb_logging=True,
    wandb_project="genrec_recommender",
    wandb_log_interval=10,
    # Model config
    model_type="tiger",  # "tiger" or "gpt2"
    num_layers=4,
    num_decoder_layers=4,
    d_model=128,
    d_ff=1024,
    num_heads=6,
    d_kv=64,
    dropout_rate=0.1,
    feed_forward_proj="relu",
    # Data config
    codebook_size=256,
    sem_id_dim=3,
    max_seq_len=20,
    # Batch layout. ``pad_to_multiple`` pads each batch to its own maximum
    # history length rounded up to this multiple (None = fixed global width).
    # ``length_bucketing`` additionally groups training samples of similar
    # length into the same batch (uses ``pad_to_multiple`` as bucket width).
    pad_to_multiple=None,
    length_bucketing=False,
    # Scheduler config
    lr_schedule="none",  # "none" or "cosine"
    num_warmup_steps=0,
    # Eval config
    beam_size=30,
    early_stop_patience=10,
    eval_test_every_epoch=2,
    eval_valid_every_n_epochs=1,
    decoding_strategy="static",
    position_encoding="original",
    simpos_item_slope=0.25,
    simpos_depth_slope=0.05,
    # Seeds model init, dropout and shuffling. The dataset's own splits are
    # seeded independently, so they stay fixed across seeds.
    seed=42,
):
    """Train a TIGER or GPT-2 recommender on semantic-ID sequences.

    One loop serves both backbones: they consume identical batches, so
    ``model_type`` is the only thing that differs. The semantic IDs come from the
    ``dataset``, which decides its own tokenizer, so this function is
    tokenizer-agnostic.

    Runs until ``epochs`` is exhausted or validation Recall@10 stops improving for
    ``early_stop_patience`` evaluations. Writes ``best_model.pt`` on every
    improvement and ``results.json`` at the end.

    Args:
        epochs: Maximum training epochs.
        batch_size: Training batch size.
        infer_batch_size: Evaluation batch size. Beam search dominates memory, so
            this is usually smaller than ``batch_size``.
        learning_rate: Adam learning rate.
        weight_decay: Adam weight decay.
        bf16: Use CUDA BF16 autocast for training and beam-search inference.
            Parameters and Adam state remain FP32. On non-CUDA devices this
            falls back to FP32.
        dataset_folder: Dataset root passed to ``dataset``.
        save_dir_root: Directory for logs, ``best_model.pt`` and ``results.json``.
        dataset: Dataset factory called with ``root``, ``train_test_split`` and
            ``max_seq_len``. Bind it through gin, e.g.
            ``train_recommender.dataset=@AmazonSeqDataset``.
        wandb_logging: Log metrics to Weights & Biases. Requires the optional
            ``wandb`` package.
        wandb_project: W&B project name.
        wandb_log_interval: Accepted for configuration compatibility; metrics are
            logged once per epoch.
        model_type: Backbone, one of :data:`SUPPORTED_MODEL_TYPES`.
        num_layers: Encoder layers (TIGER) or total layers (GPT-2).
        num_decoder_layers: Decoder layers; TIGER only.
        d_model: Hidden width. GPT-2 requires ``d_model % num_heads == 0``.
        d_ff: Feed-forward width.
        num_heads: Attention heads.
        d_kv: Per-head key/value width; TIGER only.
        dropout_rate: Dropout probability.
        feed_forward_proj: T5 feed-forward activation; TIGER only.
        codebook_size: Codes per codebook. The vocabulary is
            ``codebook_size * sem_id_dim + 1``, reserving 0 for padding.
        sem_id_dim: Codes per item. Must equal what the dataset emits, which is
            ``n_codebook`` plus one when it appends a disambiguation code.
        max_seq_len: Maximum history length in items.
        pad_to_multiple: Pad each batch to its own maximum history length rounded
            up to this multiple instead of the global width. ``None`` keeps the
            fixed global width.
        length_bucketing: Group training samples of similar length into the same
            batch, using ``pad_to_multiple`` as the bucket width.
        lr_schedule: ``"none"`` or ``"cosine"``.
        num_warmup_steps: Linear warmup steps before cosine decay.
        beam_size: Beam width at evaluation time; also the ranking cutoff.
        early_stop_patience: Non-improving validation rounds before stopping.
        eval_test_every_epoch: Run a test evaluation every N epochs even without
            a validation improvement.
        eval_valid_every_n_epochs: Validation cadence in epochs.
        decoding_strategy: ``"static"`` for catalog-trie constrained beam search,
            ``"original"`` for Tiger-style partition-constrained beam search.
        position_encoding: One of ``original`` or ``simpos``; see
            :mod:`genrec.modules.position`.
        simpos_item_slope: Non-negative SimPos slope on item distance.
        simpos_depth_slope: Non-negative SimPos slope on codebook depth distance.
        seed: Seeds model initialisation, dropout and shuffling.

    Raises:
        ValueError: If ``model_type`` is unsupported, if GPT-2's ``d_model`` is not
            divisible by ``num_heads``, if ``length_bucketing`` is set without
            ``pad_to_multiple``, if ``dataset`` is ``None``, if the dataset's codes
            per item disagree with ``sem_id_dim``, if a position-encoding mode or
            SimPos slope is invalid, or if ``decoding_strategy="static"`` and the
            dataset exposes no item catalog.
    """
    _run_config = dict(locals())
    set_seed(seed)
    model_type = model_type.lower()
    if model_type not in SUPPORTED_MODEL_TYPES:
        raise ValueError(
            f"Unknown model_type={model_type!r}; expected one of {SUPPORTED_MODEL_TYPES}."
        )
    from genrec.modules.position import validate_mode, validate_slope

    validate_mode(position_encoding)
    validate_slope("simpos_item_slope", simpos_item_slope)
    validate_slope("simpos_depth_slope", simpos_depth_slope)
    if model_type == "gpt2" and d_model % num_heads != 0:
        raise ValueError(
            f"GPT-2 requires d_model ({d_model}) to be divisible by " f"num_heads ({num_heads})."
        )
    if length_bucketing and pad_to_multiple is None:
        raise ValueError("length_bucketing=True requires pad_to_multiple to be set.")

    logger = setup_logger(save_dir_root, name=model_type)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bf16_enabled = bool(bf16 and device.type == "cuda")
    if bf16 and not bf16_enabled:
        logger.warning("BF16 requested without CUDA; falling back to FP32.")
    logger.info(
        "Training and inference precision: %s",
        "BF16 autocast" if bf16_enabled else "FP32",
    )

    vocab_size = codebook_size * sem_id_dim + 1

    model_config = {
        "num_layers": num_layers,
        "num_decoder_layers": num_decoder_layers,
        "d_model": d_model,
        "d_ff": d_ff,
        "num_heads": num_heads,
        "d_kv": d_kv,
        "dropout_rate": dropout_rate,
        "vocab_size": vocab_size,
        "pad_token_id": 0,
        "eos_token_id": 0,
        "feed_forward_proj": feed_forward_proj,
        "sem_id_dim": sem_id_dim,
        "codebook_size": codebook_size,
        "n_positions": max_seq_len * sem_id_dim + sem_id_dim,
        "decoding_strategy": decoding_strategy,
        "position_encoding": position_encoding,
        "max_seq_len": max_seq_len,
        "max_item_positions": max_seq_len + 1,
        "simpos_item_slope": simpos_item_slope,
        "simpos_depth_slope": simpos_depth_slope,
    }
    if wandb_logging:
        setup_wandb(
            project=wandb_project,
            config={
                **model_config,
                "model_type": model_type,
                "lr": learning_rate,
                "batch_size": batch_size,
                "max_seq_len": max_seq_len,
                "beam_size": beam_size,
                "bf16": bf16,
            },
        )

    # Load datasets
    if dataset is None:
        raise ValueError(
            "train_recommender() requires a `dataset` callable (bind it via gin, e.g. "
            "train_recommender.dataset=@AmazonSeqDataset); got None."
        )
    # The trainer is tokenizer-agnostic: which quantizer supplies the semantic IDs
    # (and where its checkpoint lives) is configured on the dataset itself, e.g.
    # AmazonSeqDataset.tokenizer='rqkmeans'.
    train_dataset = dataset(
        root=dataset_folder, train_test_split="train", max_seq_len=max_seq_len
    )
    valid_dataset = dataset(
        root=dataset_folder, train_test_split="valid", max_seq_len=max_seq_len
    )
    test_dataset = dataset(
        root=dataset_folder, train_test_split="test", max_seq_len=max_seq_len
    )

    # The vocabulary, the collate's offset encoding and the STATIC catalog index
    # are all derived from sem_id_dim, so a dataset that emits a different number
    # of codes per item would silently corrupt every token id. Catch it here
    # instead of debugging garbage metrics later.
    dataset_sem_id_dim = getattr(train_dataset, "sem_id_dim", None)
    if dataset_sem_id_dim is not None and dataset_sem_id_dim != sem_id_dim:
        raise ValueError(
            f"train_recommender.sem_id_dim={sem_id_dim} but the dataset emits {dataset_sem_id_dim} codes "
            f"per item. With add_disambiguation=True the dataset appends one extra code, so "
            f"sem_id_dim must be n_codebook + 1; set them consistently in the gin config."
        )

    max_history_tokens = max_seq_len * sem_id_dim
    collate_fn = functools.partial(
        t5_collate,
        codebook_size=codebook_size,
        sem_id_dim=sem_id_dim,
        max_history_tokens=max_history_tokens,
        pad_to_multiple=pad_to_multiple,
    )

    train_batch_sampler = None
    if length_bucketing:
        from genrec.data.bucketing import LengthBucketBatchSampler, history_token_lengths

        train_batch_sampler = LengthBucketBatchSampler(
            history_token_lengths(train_dataset, max_history_tokens),
            batch_size=batch_size,
            bucket_width=pad_to_multiple,
            shuffle=True,
            drop_last=True,
        )
        logger.info(
            f"Length bucketing on: {len(train_batch_sampler._buckets)} buckets of "
            f"{pad_to_multiple} tokens"
        )

    if train_batch_sampler is not None:
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=train_batch_sampler,
            num_workers=4,
            pin_memory=True,
            collate_fn=collate_fn,
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True,
            drop_last=True,
            collate_fn=collate_fn,
        )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=infer_batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=infer_batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    logger.info(
        f"Train: {len(train_loader)} batches, Valid: {len(valid_loader)}, Test: {len(test_loader)}"
    )

    # Model
    model = build_recommender(model_type, model_config).to(device)
    total_params, emb_params = model.num_parameters
    logger.info(
        f"Model: {model_type}, Device: {device}, " f"Params: {total_params:,} (emb: {emb_params:,})"
    )

    # STATIC constrained decoding: build the catalog trie index once from the
    # full item catalog and attach it to the model. Fail fast rather than
    # silently changing strategies when the catalog configuration is invalid.
    if decoding_strategy == "static":
        catalog_codes = getattr(train_dataset, "sem_ids_list", None)
        if catalog_codes is None:
            raise ValueError(
                "decoding_strategy='static' requires the dataset to expose the "
                "full item catalog as sem_ids_list. Use decoding_strategy='original' "
                "for datasets without catalog Semantic IDs."
            )

        import numpy as np

        catalog_arr = np.asarray(catalog_codes, dtype=np.int64)
        if catalog_arr.ndim != 2 or catalog_arr.shape[1] != sem_id_dim:
            raise ValueError(
                "STATIC catalog shape must be [num_items, sem_id_dim]; got "
                f"{catalog_arr.shape} with sem_id_dim={sem_id_dim}. If "
                "AmazonSeqDataset.add_disambiguation=True, update sem_id_dim and "
                "the model vocabulary consistently or disable the suffix."
            )
        model.set_catalog(catalog_arr, codebook_size=codebook_size, device=device)
        logger.info(
            f"Built STATIC catalog index from {catalog_arr.shape[0]} items "
            f"(sem_id_dim={catalog_arr.shape[1]})."
        )

    # Optimizer
    optimizer = Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    # LR scheduler
    scheduler = None
    if lr_schedule == "cosine" and epochs > 0:
        total_steps = len(train_loader) * epochs
        if num_warmup_steps > 0:
            warmup_scheduler = LinearLR(optimizer, start_factor=0.01, total_iters=num_warmup_steps)
            cosine_scheduler = CosineAnnealingLR(optimizer, T_max=total_steps - num_warmup_steps)
            scheduler = SequentialLR(
                optimizer, [warmup_scheduler, cosine_scheduler], milestones=[num_warmup_steps]
            )
        else:
            scheduler = CosineAnnealingLR(optimizer, T_max=total_steps)
        logger.info(f"Using cosine schedule, warmup={num_warmup_steps}, total_steps={total_steps}")
    else:
        logger.info("Using plain Adam, no scheduler")

    # Early stopping state
    best_valid_recall10 = 0.0
    best_epoch = -1
    early_stop_counter = 0
    best_valid_metrics: Dict[str, float] = {}
    best_test_metrics: Dict[str, float] = {}

    def evaluate(loader, desc="Eval"):
        model.eval()
        all_recalls = {5: [], 10: []}
        all_ndcgs = {5: [], 10: []}

        with torch.no_grad(), torch.amp.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=bf16_enabled,
        ):
            for batch in tqdm(loader, desc=desc):
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"]  # offset-encoded targets
                B_cur = input_ids.size(0)

                preds = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    num_beams=beam_size,
                )
                # Remove decoder_start_token (first token)
                preds = preds[:, 1:]
                # Reshape: (B * beam_size, sem_id_dim) -> (B, beam_size, sem_id_dim)
                preds = preds.reshape(B_cur, beam_size, -1).cpu()

                pos_index = calculate_pos_index(preds, labels, maxk=beam_size)
                for k in [5, 10]:
                    all_recalls[k].append(recall_at_k(pos_index, k))
                    all_ndcgs[k].append(ndcg_at_k(pos_index, k))

        metrics = {}
        for k in [5, 10]:
            metrics[f"Recall@{k}"] = sum(all_recalls[k]) / len(all_recalls[k])
            metrics[f"NDCG@{k}"] = sum(all_ndcgs[k]) / len(all_ndcgs[k])
        model.train()
        return metrics

    # Training loop
    for epoch in range(epochs):
        model.train()
        if train_batch_sampler is not None:
            train_batch_sampler.set_epoch(epoch)
        total_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=bf16_enabled,
            ):
                loss, _ = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        logger.info(f"Epoch {epoch} - loss: {avg_loss:.4f}")

        log_dict = {"epoch": epoch, "train/loss": avg_loss}

        # Valid evaluation (skip non-eval epochs)
        if (epoch + 1) % eval_valid_every_n_epochs == 0 or epoch == 0:
            valid_metrics = evaluate(valid_loader, desc=f"Valid (Epoch {epoch})")
            logger.info(f"Epoch {epoch} - Valid: {valid_metrics}")

            for k, v in valid_metrics.items():
                log_dict[f"eval/valid_{k}"] = v

            cur_recall10 = valid_metrics["Recall@10"]

            # Check improvement
            if cur_recall10 > best_valid_recall10:
                best_valid_recall10 = cur_recall10
                best_epoch = epoch
                early_stop_counter = 0
                best_valid_metrics = dict(valid_metrics)

                # Save best model
                os.makedirs(save_dir_root, exist_ok=True)
                torch.save(model.state_dict(), os.path.join(save_dir_root, "best_model.pt"))
                logger.info(f"New best Valid R@10={cur_recall10:.4f} at epoch {epoch}")

                # Test evaluation on improvement
                test_metrics = evaluate(test_loader, desc=f"Test (Epoch {epoch})")
                logger.info(f"Epoch {epoch} - Test: {test_metrics}")
                best_test_metrics = dict(test_metrics)
                for k, v in test_metrics.items():
                    log_dict[f"eval/test_{k}"] = v
            else:
                early_stop_counter += 1
                logger.info(f"No improvement. Counter: {early_stop_counter}/{early_stop_patience}")

                # Still run test periodically
                if (epoch + 1) % eval_test_every_epoch == 0:
                    test_metrics = evaluate(test_loader, desc=f"Test (Epoch {epoch})")
                    logger.info(f"Epoch {epoch} - Test: {test_metrics}")
                    for k, v in test_metrics.items():
                        log_dict[f"eval/test_{k}"] = v

        wandb_log(log_dict, enabled=wandb_logging)

        if early_stop_counter >= early_stop_patience:
            logger.info(f"Early stopping at epoch {epoch}. Best epoch: {best_epoch}")
            break

    logger.info(f"Training done. Best Valid R@10={best_valid_recall10:.4f} at epoch {best_epoch}")

    results_path = save_run_results(
        save_dir=save_dir_root,
        model=model_type,
        split=get_run_category(),
        seed=seed,
        metrics={
            **{f"test_{name}": value for name, value in best_test_metrics.items()},
            **{f"valid_{name}": value for name, value in best_valid_metrics.items()},
        },
        config=_run_config,
        extra={
            "best_epoch": best_epoch,
            "tokenizer": getattr(train_dataset, "tokenizer", None),
            "num_items": len(getattr(train_dataset, "sem_ids_list", [])),
            "checkpoint": os.path.join(save_dir_root, "best_model.pt"),
        },
    )
    logger.info(f"Wrote {results_path}")

    wandb_finish(enabled=wandb_logging)


if __name__ == "__main__":
    parse_config()
    train_recommender()
