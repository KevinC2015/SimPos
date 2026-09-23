"""Logging setup and gin config parsing shared by the trainers."""

import argparse
import logging
import os
from datetime import datetime

import gin

__all__ = ["get_run_category", "parse_config", "setup_logger"]


def setup_logger(save_dir: str, name: str = "train") -> logging.Logger:
    """
    Setup logger to write to both file and console.

    Args:
        save_dir: Directory to save log file
        name: Logger name (also used in log filename)

    Returns:
        Configured logger instance
    """
    os.makedirs(save_dir, exist_ok=True)
    save_dir = os.path.abspath(save_dir)
    logger = logging.getLogger(name)
    if logger.handlers and getattr(logger, "_genrec_save_dir", None) == save_dir:
        return logger
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    logger._genrec_save_dir = save_dir

    # File handler - debug level
    log_file = os.path.join(save_dir, f"{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))

    # Console handler - info level
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter('%(message)s'))

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger







# Process-global context populated by parse_config(). Lets trainers read the
# resolved --category without threading it through every gin signature.
_RUN_CONTEXT: dict = {}


def get_run_category(default: str = "unknown") -> str:
    """Return --category as resolved by the most recent parse_config() call."""
    return _RUN_CONTEXT.get("category", default)


def parse_config():
    """
    Parse the gin config file, substituting the {category} placeholder.

    A config may use {category} anywhere a path or run name depends on which
    Amazon category is being processed, so one config serves every category
    without its outputs colliding.

    Examples:
        python trainer.py config.gin --category All_Beauty
        python trainer.py config.gin --category Video_Games --gin "fit_rqkmeans.n_codebook=6"

    Returns:
        The parsed argparse.Namespace (config_path, category, gin). Most call sites
        ignore the return value; trainers that want the resolved category should
        prefer `get_run_category()`.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("config_path", type=str, help="Path to gin config file.")
    parser.add_argument("--category", type=str, default="All_Beauty",
                        help="Amazon Reviews 2023 category. Replaces {category} in the config. "
                             "See `python -m genrec.data.amazon --list-categories`.")
    parser.add_argument("--gin", action="append", default=[],
                        help="Gin parameter overrides (can be specified multiple times).")
    args = parser.parse_args()

    # Read config file
    with open(args.config_path, 'r') as f:
        config_content = f.read()

    # Replace the {category} placeholder if --category is provided
    if args.category:
        config_content = config_content.replace('{category}', args.category)

    # Parse config
    gin.parse_config(config_content)

    # Apply additional gin bindings (also substituting {category})
    if args.gin:
        if args.category:
            args.gin = [g.replace('{category}', args.category) for g in args.gin]
        gin.parse_config(args.gin)

    _RUN_CONTEXT["category"] = args.category
    _RUN_CONTEXT["config_path"] = args.config_path
    return args
