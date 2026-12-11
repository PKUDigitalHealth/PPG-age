"""Shared training and checkpoint utilities."""

import logging
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch


LATEST_CHECKPOINT = "ckpt.pth.tar"
BEST_CHECKPOINT = "ckpt.best.pth.tar"
TRAINING_LOG = "training.log"


class AverageMeter:
    """Track the latest value and a sample-weighted running average."""

    def __init__(self, name, fmt=":f"):
        self.name = name
        self.fmt = fmt.removeprefix(":")
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        return f"{self.name} {self.val:{self.fmt}} ({self.avg:{self.fmt}})"


class ProgressMeter:
    """Log batch progress and the attached meters."""

    def __init__(self, num_batches, meters, prefix=""):
        self.num_batches = num_batches
        self.batch_width = len(str(num_batches))
        self.meters = meters
        self.prefix = prefix

    def display(self, batch):
        entries = [f"{self.prefix}[{batch:{self.batch_width}d}/{self.num_batches}]"]
        entries.extend(str(meter) for meter in self.meters)
        logging.info("\t".join(entries))


def prepare_output_dir(output_dir, overwrite=False, resume=False):
    """Create a run directory and handle existing artifacts without prompting."""
    if overwrite and resume:
        raise ValueError("Choose either overwrite or resume.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if overwrite:
        for name in (LATEST_CHECKPOINT, BEST_CHECKPOINT, TRAINING_LOG):
            (output_dir / name).unlink(missing_ok=True)
    elif not resume and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory {output_dir} is not empty. Use --overwrite or --resume.")


def save_checkpoint(state, is_best, output_dir):
    """Publish complete checkpoint files after serialization succeeds."""
    output_dir = Path(output_dir)
    with TemporaryDirectory(dir=output_dir) as staging:
        latest = Path(staging) / LATEST_CHECKPOINT
        torch.save(state, latest)
        if is_best:
            best = latest.with_name(BEST_CHECKPOINT)
            shutil.copyfile(latest, best)
        latest.replace(output_dir / LATEST_CHECKPOINT)
        if is_best:
            best.replace(output_dir / BEST_CHECKPOINT)


def load_checkpoint(path, map_location="cpu"):
    """Load a trusted checkpoint, including legacy training metadata."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError as error:
        if "weights_only" not in str(error):
            raise
        return torch.load(path, map_location=map_location)
