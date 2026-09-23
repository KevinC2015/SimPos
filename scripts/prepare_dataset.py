#!/usr/bin/env python
"""Prepare an Amazon Reviews 2023 category: download, k-core catalog, embeddings.

Runs the two preparation stages every tokenizer depends on:

1. **Catalog** — download the raw review file if needed, deduplicate repeat
   (user, item) interactions, apply k-core filtering, and cache the resulting item
   ordering and user histories (:func:`genrec.data.amazon.build_catalog`).
2. **Embeddings** — render each surviving item with the ``rich`` item-text profile
   and cache its sentence embedding (:class:`genrec.data.amazon.AmazonItemDataset`).

Doing this once up front keeps the three tokenizers comparable, because they all
read the same embeddings, and makes the one GPU-hungry step explicit instead of a
side effect of whichever trainer happens to run first.

Usage:
    python scripts/prepare_dataset.py --category All_Beauty
    python scripts/prepare_dataset.py --category Video_Games --k-core 5
    python scripts/prepare_dataset.py --category All_Beauty --profile lean
    python scripts/prepare_dataset.py --category All_Beauty --check   # verify only
    python scripts/prepare_dataset.py --list-categories
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def parse_args(argv=None) -> argparse.Namespace:
    """Parse command-line arguments."""
    from genrec.data.amazon import (
        DEFAULT_ENCODER_MODEL,
        DEFAULT_ITEM_TEXT_PROFILE,
        DEFAULT_K_CORE,
        ENCODER_PRESETS,
        ITEM_TEXT_PROFILES,
    )

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--category", nargs="+", help="One or more Amazon 2023 categories.")
    parser.add_argument("--root", default="dataset/amazon2023", help="Dataset root.")
    parser.add_argument(
        "--k-core", type=int, default=DEFAULT_K_CORE, help="Minimum interactions per user and item."
    )
    parser.add_argument(
        "--encoder",
        default=DEFAULT_ENCODER_MODEL,
        help=(
            "SentenceTransformer preset, model id, or local path. Presets: "
            + ", ".join(ENCODER_PRESETS)
        ),
    )
    parser.add_argument(
        "--profile",
        default=DEFAULT_ITEM_TEXT_PROFILE,
        choices=sorted(ITEM_TEXT_PROFILES),
        help="Item-text profile.",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Encoding batch size.")
    parser.add_argument("--source", default="huggingface", choices=("huggingface", "mcauley"))
    parser.add_argument(
        "--keep-duplicates",
        action="store_true",
        help="Keep repeat (user, item) interactions instead of only the first.",
    )
    parser.add_argument(
        "--max-reviews", type=int, default=None, help="Read only the first N reviews."
    )
    parser.add_argument("--force", action="store_true", help="Rebuild catalog and embeddings.")
    parser.add_argument(
        "--check", action="store_true", help="Only verify existing artifacts; build nothing."
    )
    parser.add_argument("--list-categories", action="store_true", help="List categories and exit.")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    """Prepare every requested category. Returns a process exit status."""
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from genrec.data.amazon import (
        AMAZON_CATEGORIES,
        AmazonItemDataset,
        build_catalog,
        load_catalog,
        profile_fields,
    )

    if args.list_categories:
        print(f"{len(AMAZON_CATEGORIES)} categories (sizes in thousands, before filtering):\n")
        for name, size in sorted(AMAZON_CATEGORIES.items()):
            print(f"  {name:32s} {size['reviews']:>10,} reviews {size['items']:>8,} items")
        return 0

    if not args.category:
        print("error: --category is required (or use --list-categories)")
        return 2

    print(f"profile={args.profile} fields={profile_fields(args.profile)} k_core={args.k_core}")
    failures = 0
    for category in args.category:
        try:
            if not args.check:
                build_catalog(
                    category=category,
                    root=args.root,
                    k_core=args.k_core,
                    source=args.source,
                    deduplicate=not args.keep_duplicates,
                    max_reviews=args.max_reviews,
                    force=args.force,
                )
            catalog = load_catalog(args.root, category, args.k_core)
            dataset = AmazonItemDataset(
                root=args.root,
                category=category,
                k_core=args.k_core,
                encoder_model_name=args.encoder,
                item_text_profile=args.profile,
                encode_batch_size=args.batch_size,
                force_regenerate=args.force and not args.check,
            )
            print(
                f"OK   {category}: {catalog['num_users']:,} users, {dataset.num_items:,} items, "
                f"{catalog['num_interactions']:,} interactions, dim={dataset.dim}"
            )
        except Exception as exc:  # noqa: BLE001 - report and continue over categories
            failures += 1
            print(f"FAIL {category}: {type(exc).__name__}: {exc}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
