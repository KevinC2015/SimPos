<div align="center">
  <img src="./assets/simpos.svg" width="800"/>

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/) [![PyTorch](https://img.shields.io/badge/PyTorch-2.9%2B-ee4c2c)](https://pytorch.org/) [![License](https://img.shields.io/badge/license-MIT-green)](#license) [![contributions welcome](https://img.shields.io/badge/contributions-welcome-brightgreen.svg?style=flat)](../../issues)

  <h4>Position-aware Generative Recommendation</h4>
</div>

------

**SimPos is a position-encoding method for generative recommendation with
semantic IDs.** The repository includes the data, tokenization, model, and decoding
pipeline needed to evaluate it with TIGER and GPT-2.

The repository is named **SimPos**. The Python distribution and import package
remain **`genrec`**.

## Main contribution: SimPos position encoding

A semantic-ID tokenizer represents each item with several codes. After flattening
a user history, these codes become one token sequence:

```text
item 0: [code 1, code 2, code 3]
item 1: [code 1, code 2, code 3]
item 2: [code 1, code 2, code 3]
```

A conventional one-dimensional position treats every code as another time step.
It does not explicitly distinguish:

- **item distance**, which represents order and recency in the user history;
- **code depth**, which identifies a code's role inside an item's semantic ID.

SimPos assigns both coordinates to flattened token index `r`. If each item has
`D` codes:

```text
item(r)  = floor(r / D)
depth(r) = (r mod D) + 1
```

For query `q` and key `k`, SimPos adds a fixed bias to the attention score:

```text
B(q, k) = -λ_item  × |item(q)  - item(k)|
          -λ_depth × |depth(q) - depth(k)|
```

The two slopes have separate roles:

- `λ_item` controls how attention changes with distance between items.
- `λ_depth` controls how attention changes across semantic-code depths.
- Setting `λ_depth = 0` produces an item-distance-only variant.

SimPos uses nonnegative global slopes shared by all attention heads. It adds **no
learned parameters** and uses the same coordinate system during teacher-forced
training and cached beam search.

### Backbone integration

| Backbone | SimPos integration |
|---|---|
| **TIGER** | Replaces T5 relative-position bias in encoder self-attention, decoder self-attention, and decoder-to-encoder cross-attention |
| **GPT-2** | Zeros and freezes learned absolute position embeddings, then applies SimPos as an additive causal attention bias |
| **Generation** | Reuses the same item and depth coordinates at every cached decoding step |

The native backbone position encodings remain available through
`position_encoding='original'`. For TIGER with SimPos, keep
`pad_to_multiple=None`, the default, so fixed right-aligned item slots remain
consistent.

Enable SimPos with:

```bash
--gin "train_recommender.position_encoding='simpos'" \
--gin "train_recommender.simpos_item_slope=0.8" \
--gin "train_recommender.simpos_depth_slope=0.2"
```

The separate item-distance and code-depth terms, together with their use in
encoder, decoder, and cross-attention, define the SimPos method implemented here.

## Supported pipeline

| Component | Implementations |
|---|---|
| Dataset | Amazon Reviews 2023 |
| Item encoder | Qwen3 Embedding 0.6B (README default), Sentence-T5 XL |
| Semantic-ID tokenizer | RQ-KMeans, RQ-VAE |
| Recommender | TIGER, GPT-2 |
| Position encoding | SimPos, native backbone encoding |
| Decoding | Catalog-constrained STATIC beam search, original partition-constrained beam search |

## Installation

SimPos requires Python 3.9 or newer.

```bash
cd SimPos
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Optional dependencies:

```bash
python -m pip install -e '.[logging]'  # Weights & Biases
python -m pip install -e '.[dev]'      # development and lint tools
```

`pyproject.toml` defines install requirements. `requirements.txt` records the
pinned experiment environment.

## Quick start

This example uses `Sports_and_Outdoors`, 10-core filtering, RQ-KMeans, TIGER, and
SimPos. Keep the category, k-core, encoder, and semantic-ID geometry consistent
across all stages.

```bash
# 1. Build the catalog and item-embedding cache.
python scripts/prepare_dataset.py \
  --category Sports_and_Outdoors \
  --k-core 10 \
  --encoder qwen3-embedding-0.6b \
  --profile rich

# 2. Fit RQ-KMeans semantic IDs.
python -m genrec.trainers.rqkmeans_trainer \
  config/tokenizer/rqkmeans.gin \
  --category Sports_and_Outdoors \
  --gin "K_CORE=10" \
  --gin "ITEM_ENCODER='qwen3-embedding-0.6b'"

# 3. Train TIGER with SimPos.
python -m genrec.trainers.recommender_trainer \
  config/recommender/tiger.gin \
  --category Sports_and_Outdoors \
  --gin "K_CORE=10" \
  --gin "ITEM_ENCODER='qwen3-embedding-0.6b'" \
  --gin "AmazonSeqDataset.tokenizer='rqkmeans'" \
  --gin "train_recommender.position_encoding='simpos'"
```

To use GPT-2, replace `config/recommender/tiger.gin` with
`config/recommender/gpt2.gin`.

To fit RQ-VAE instead:

```bash
python -m genrec.trainers.rqvae_trainer \
  config/tokenizer/rqvae.gin \
  --category Sports_and_Outdoors \
  --gin "K_CORE=10" \
  --gin "ITEM_ENCODER='qwen3-embedding-0.6b'"
```

Then set `AmazonSeqDataset.tokenizer='rqvae'` in the recommender command.


## Utility scripts

| Script | Purpose |
|---|---|
| `scripts/prepare_dataset.py` | Build catalogs and embedding caches |
| `scripts/run_pipeline.sh` | Build data and embeddings over a multi-GPU grid; it does not train models |
| `scripts/run_tokenizers.sh` | Fit RQ-KMeans and RQ-VAE over the prepared grid |
| `scripts/run_recommender.sh` | Run one GPT-2 + RQ-KMeans + SimPos experiment |

The grid scripts assume a multi-GPU machine. Prefer the explicit quick-start
commands for a first run.

Weights & Biases is optional and disabled in the checked-in gin profiles. Install
`.[logging]` and set `train_recommender.wandb_logging=True` to enable it.

## Project structure

```text
SimPos/
├── config/                    # Gin profiles
├── genrec/
│   ├── data/                  # Amazon 2023 preparation and datasets
│   ├── decoding/              # Constrained beam search
│   ├── models/                # TIGER and GPT-2
│   ├── modules/               # SimPos and shared neural components
│   ├── tokenizers/            # RQ-KMeans and RQ-VAE
│   └── trainers/              # Training entry points
├── scripts/                   # Data and experiment launchers
├── LICENSE
├── pyproject.toml
├── requirements.txt
└── README.md
```

## References

- [TIGER: Recommender Systems with Generative Retrieval](https://arxiv.org/abs/2305.05065)
- [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/)
- [STATIC constraint decoding](https://github.com/youtube/static-constraint-decoding)
- [RQ-VAE Recommender](https://github.com/EdoardoBotta/RQ-VAE-Recommender)


## License

SimPos is released under the [MIT License](LICENSE).
