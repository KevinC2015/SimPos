"""Training and fitting entry points.

Tokenizer fitting (pick one; both read the same item embeddings):

===============================================  ==================================
Module                                           Entry point
===============================================  ==================================
:mod:`genrec.trainers.rqvae_trainer`             ``train`` (SGD, RQ-VAE)
:mod:`genrec.trainers.rqkmeans_trainer`          ``fit_rqkmeans`` (one pass)
===============================================  ==================================

Recommender training:

:mod:`genrec.trainers.recommender_trainer`
    ``train`` — shared loop for the TIGER and GPT-2 backbones.

Each module is runnable as a script and takes a gin config plus ``--category``::

    python -m genrec.trainers.rqkmeans_trainer config/tokenizer/rqkmeans.gin --category All_Beauty
    python -m genrec.trainers.recommender_trainer config/recommender/tiger.gin --category All_Beauty
"""

from genrec.trainers.trainer_utils import (
    TrainerConfig,
    get_parameter_count,
    load_checkpoint,
    log_training_info,
    require_wandb,
    save_checkpoint,
    save_run_results,
    set_seed,
    setup_accelerator,
    setup_wandb,
    wandb_finish,
    wandb_log,
)

__all__ = [
    "TrainerConfig",
    "get_parameter_count",
    "load_checkpoint",
    "log_training_info",
    "require_wandb",
    "save_checkpoint",
    "save_run_results",
    "set_seed",
    "setup_accelerator",
    "setup_wandb",
    "wandb_finish",
    "wandb_log",
]
