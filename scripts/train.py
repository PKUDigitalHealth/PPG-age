"""Train Net1D on the training and validation splits of a PPG age CSV."""

import argparse
import logging
import math
import shutil
import time
from pathlib import Path

import pandas as pd
import torch
import yaml
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from ppg_age import DistLoss, Net1D, PPGAgeDB
from ppg_age.losses.loss_utils import get_batch_theoretical_labels, get_label_distribution
from ppg_age.utils import (
    BEST_CHECKPOINT,
    TRAINING_LOG,
    AverageMeter,
    ProgressMeter,
    load_checkpoint,
    prepare_output_dir,
    save_checkpoint,
)


DEFAULT_CONFIG = Path("configs/net1d_ppg_age.yaml")


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter, allow_abbrev=False
    )
    checkpoint_dir = Path("checkpoints/net1d")
    parser.add_argument("--csv-path", type=Path, required=True,
                        help="path to the input CSV table with train and valid split assignments")
    parser.add_argument("--config", type=Path, default=argparse.SUPPRESS,
                        help=f"Net1D YAML configuration (default: {DEFAULT_CONFIG})")
    parser.add_argument("--output-dir", type=Path, default=argparse.SUPPRESS,
                        help=f"checkpoints and log directory (default: {checkpoint_dir}, "
                             "or the resumed checkpoint directory)")
    output_action = parser.add_mutually_exclusive_group()
    output_action.add_argument("--overwrite", action="store_true", help="replace existing training artifacts")
    output_action.add_argument("--resume", type=Path, help="resume from a training checkpoint")
    parser.add_argument("--loss", choices=("mae", "mse"), default="mae", help="base regression loss for Dist Loss")
    parser.add_argument("--loss-weight", type=float, default=1.0, help="distribution-loss weight")
    parser.add_argument("--bw-method", type=float, default=0.5, help="KDE bandwidth factor")
    parser.add_argument("--min-label", type=float, default=21.0, help="minimum theoretical age label")
    parser.add_argument("--max-label", type=float, default=111.0, help="maximum theoretical age label")
    parser.add_argument("--step", type=float, default=1.0, help="theoretical age-label spacing")
    parser.add_argument("--regularization-strength", type=float, default=0.01,
                        help="soft-sort regularization strength")
    parser.add_argument("--lr", type=float, default=3e-3, help="initial Adam learning rate")
    parser.add_argument("--epochs", type=int, default=20, help="total number of training epochs")
    parser.add_argument("--batch-size", type=int, default=2048, help="training and validation batch size")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader worker count")
    parser.add_argument("--device", default=None,
                        help="PyTorch device (CUDA when available, otherwise CPU)")
    parser.add_argument("--print-freq", type=int, default=5, help="batches between log entries")
    args = parser.parse_args()

    if min(args.batch_size, args.epochs, args.print_freq) <= 0 or args.workers < 0:
        parser.error("batch size, epochs, and print frequency must be positive, and workers nonnegative")
    if not hasattr(args, "config"):
        args.config = Path(__file__).resolve().parents[1] / DEFAULT_CONFIG
    if not hasattr(args, "output_dir"):
        args.output_dir = args.resume.parent if args.resume else checkpoint_dir
    return args


def train_epoch(loader, model, loss_fn, optimizer, epoch, print_freq, device, theoretical_labels):
    batch_time = AverageMeter("Time", ":6.2f")
    losses = AverageMeter("Loss", ":.3f")
    progress = ProgressMeter(len(loader), [batch_time, losses], prefix=f"Train epoch {epoch}: ")

    model.train()
    end = time.perf_counter()
    for index, (_, inputs, targets) in enumerate(loader):
        inputs = inputs.to(device=device, dtype=torch.float32, non_blocking=True)
        targets = targets.to(device=device, dtype=torch.float64, non_blocking=True).unsqueeze(1)
        optimizer.zero_grad()
        predictions = model(inputs).double()
        loss = loss_fn(predictions, targets, theoretical_labels)

        value = loss.item()
        if not math.isfinite(value) or value > 1e6:
            raise ValueError(f"Invalid training loss: {value}")
        loss.backward()
        optimizer.step()

        losses.update(value, inputs.size(0))
        batch_time.update(time.perf_counter() - end)
        end = time.perf_counter()
        if index % print_freq == 0:
            progress.display(index + 1)
    return losses.avg


@torch.no_grad()
def validate(loader, model, device, print_freq):
    mae = AverageMeter("MAE", ":.3f")
    mse = AverageMeter("MSE", ":.3f")
    progress = ProgressMeter(len(loader), [mae, mse], prefix="Valid: ")

    model.eval()
    for index, (_, inputs, targets) in enumerate(loader):
        inputs = inputs.to(device=device, dtype=torch.float32, non_blocking=True)
        targets = targets.to(device=device, non_blocking=True).unsqueeze(1)
        errors = model(inputs) - targets
        mae.update(errors.abs().mean().item(), inputs.size(0))
        mse.update(errors.square().mean().item(), inputs.size(0))
        if index % print_freq == 0:
            progress.display(index + 1)

    return mae.avg, mse.avg


def main():
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    df = pd.read_csv(args.csv_path)
    train_data = df[df["split"] == "train"]
    valid_data = df[df["split"] == "valid"]
    if train_data.empty or valid_data.empty:
        raise ValueError("PPG table must contain nonempty train and valid splits")
    if len(train_data) < args.batch_size:
        raise ValueError("--batch-size exceeds the training split size with drop_last enabled")

    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(PPGAgeDB(train_data, split="train"), shuffle=True, drop_last=True, **loader_options)
    valid_loader = DataLoader(PPGAgeDB(valid_data, split="valid"), **loader_options)

    ages = train_data["Age"].to_numpy(dtype=float)
    density = get_label_distribution(ages, args.bw_method, args.min_label, args.max_label, args.step)
    labels = get_batch_theoretical_labels(density, args.batch_size, args.min_label, step=args.step)
    theoretical_labels = torch.as_tensor(labels, dtype=torch.float32, device=device).double().reshape(-1, 1)
    loss_fn = DistLoss(loss_fn=args.loss, loss_weight=args.loss_weight,
                       regularization_strength=args.regularization_strength)

    with args.config.open(encoding="utf-8") as config_file:
        model = Net1D(**yaml.safe_load(config_file)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    start_epoch = 0
    best_loss = math.inf
    scheduler_last_epoch = -1
    scheduler_state = None
    source_best_to_copy = None
    if args.resume:
        checkpoint = load_checkpoint(args.resume, map_location=device)
        ckpt_loss = checkpoint.get("loss")
        if ckpt_loss is not None and ckpt_loss != args.loss:
            raise ValueError(f"--loss ({args.loss}) does not match checkpoint loss ({ckpt_loss})")
        start_epoch = checkpoint["epoch"]
        if start_epoch >= args.epochs:
            raise ValueError(f"--epochs must be greater than the completed epoch count ({start_epoch})")
        optimizer_state = checkpoint["optimizer"]
        if any("betas" not in group for group in optimizer_state["param_groups"]):
            raise ValueError("--resume requires a checkpoint trained with Adam")
        model.load_state_dict(checkpoint["state_dict"])
        optimizer.load_state_dict(optimizer_state)
        scheduler_state = checkpoint.get("scheduler")
        if scheduler_state is None or scheduler_state["T_max"] != args.epochs:
            # Position a fresh epoch-based scheduler for legacy or extended runs.
            scheduler_state = None
            scheduler_last_epoch = start_epoch - 1
            for group in optimizer.param_groups:
                group.setdefault("initial_lr", args.lr)

        dest_best = args.output_dir / BEST_CHECKPOINT
        source_best = args.resume.with_name(BEST_CHECKPOINT)
        if dest_best.is_file():
            best_loss = checkpoint["best_loss"]
        elif source_best.is_file():
            best_loss = checkpoint["best_loss"]
            source_best_to_copy = source_best

    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5, last_epoch=scheduler_last_epoch)
    if scheduler_state is not None:
        scheduler.load_state_dict(scheduler_state)

    prepare_output_dir(args.output_dir, overwrite=args.overwrite, resume=args.resume is not None)
    if source_best_to_copy is not None:
        shutil.copyfile(source_best_to_copy, args.output_dir / BEST_CHECKPOINT)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(message)s",
        handlers=[logging.FileHandler(args.output_dir / TRAINING_LOG, encoding="utf-8"), logging.StreamHandler()],
    )
    logging.info("Arguments: %s", args)
    logging.info("Training on %s with %d train and %d valid samples", device, len(train_data), len(valid_data))
    if args.resume:
        logging.info("Resumed %s after epoch %d", args.resume, start_epoch)

    for epoch in range(start_epoch + 1, args.epochs + 1):
        train_loss = train_epoch(train_loader, model, loss_fn, optimizer, epoch,
                                 args.print_freq, device, theoretical_labels)
        val_mae, val_mse = validate(valid_loader, model, device, args.print_freq)
        if not all(map(math.isfinite, (val_mae, val_mse))):
            raise ValueError(f"Invalid validation metrics: MAE {val_mae}, MSE {val_mse}")

        loss_metric = val_mae if args.loss == "mae" else val_mse
        is_best = loss_metric < best_loss
        best_loss = min(loss_metric, best_loss)
        scheduler.step()
        save_checkpoint({
            "epoch": epoch,
            "model": "Net1D",
            "loss": args.loss,
            "best_loss": best_loss,
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
        }, is_best, args.output_dir)
        logging.info("Epoch %d/%d: train loss %.4f, validation MAE %.4f, MSE %.4f, best %.4f",
                     epoch, args.epochs, train_loss, val_mae, val_mse, best_loss)


if __name__ == "__main__":
    main()
