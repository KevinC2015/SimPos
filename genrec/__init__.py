"""SimPos: a model zoo for generative recommendation.

Generative recommendation is split into two interchangeable stages:

1. **Tokenize** — turn each item's metadata embedding into a short tuple of
   discrete codes (its *semantic ID*). See :mod:`genrec.tokenizers`:
   :class:`~genrec.tokenizers.rqvae.RqVae` and
   :class:`~genrec.tokenizers.rqkmeans.RqKmeans`.
2. **Recommend** — autoregressively generate the next item's semantic ID from the
   user's history. See :mod:`genrec.models`: :class:`~genrec.models.tiger.Tiger`
   (encoder-decoder) and :class:`~genrec.models.gpt2.GPT2` (decoder-only), decoded
   with the constrained beam search in :mod:`genrec.decoding`.

Any tokenizer pairs with any backbone. SimPos position encoding, the package's main
contribution, adds separate fixed attention biases for distance between items and
codebook depth within each semantic ID. :mod:`genrec.data` builds the item text
(rich metadata by default), caches the embeddings, and serves the sequences.
"""

# SimPos is a PyTorch-only project. Disable the optional TensorFlow/Flax paths in
# transformers before any submodule imports it, so a broken or absent TF install
# cannot break `import genrec`. setdefault preserves any explicit user override.
import os

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

__version__ = "1.0.0"

#: Subpackages resolved on first attribute access. Importing them eagerly would
#: make `import genrec` load the T5 and GPT-2 backbones even for a script that only
#: needs, say, the RQ-KMeans tokenizer. `import genrec.models` and `from genrec
#: import models` both still work; they just pay for what they use.
_SUBMODULES = ("data", "decoding", "models", "modules", "tokenizers", "trainers")

__all__ = [*_SUBMODULES, "__version__"]


def __getattr__(name: str):
    """Import a subpackage on first access (PEP 562).

    Raises:
        AttributeError: If ``name`` is not one of :data:`_SUBMODULES`.
    """
    if name in _SUBMODULES:
        import importlib

        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module  # subsequent lookups skip this hook
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    """List the eagerly bound names plus the lazy subpackages."""
    return sorted({*globals(), *_SUBMODULES})
