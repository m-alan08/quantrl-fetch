"""SAC + HER continuation of a distilled quantized checkpoint."""

from pathlib import Path

from quantrl.checkpoint import load_checkpoint
from quantrl.config import RunConfig
from quantrl.training import train


def run_post_training(config: RunConfig, verbose: bool = True):
    if not config.train.init_checkpoint:
        raise ValueError("Post-training requires train.init_checkpoint")
    checkpoint = load_checkpoint(Path(config.train.init_checkpoint))
    if "distillation" not in checkpoint["metadata"]:
        raise ValueError("Post-training requires a distilled checkpoint")
    return train(config, verbose=verbose)
