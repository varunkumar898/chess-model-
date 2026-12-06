"""Mixed-precision policy training with gradient accumulation and auto-resume.

Loads sharded .npz files from data/processed, trains a 10M/25M/50M Transformer
or ResNet policy network with cosine LR + warmup, checkpoints atomically to
Drive every ~15 minutes (or N steps), auto-resumes from latest.pt after
disconnect, and logs loss + top-1 / top-5 move accuracy.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, IterableDataset
import yaml

from src.model import ModelConfig, PolicyAgent, build_policy_model, count_parameters


class ShardedChessDataset(IterableDataset):
    """Memory-efficient iterable dataset over sharded .npz files."""

    def __init__(self, split_dir: Path, shuffle: bool = True, seed: int = 42) -> None:
        super().__init__()
        self.shards = sorted(split_dir.glob("shard_*.npz"))
        if not self.shards:
            raise FileNotFoundError(f"No shard_*.npz files found in {split_dir}")
        self.shuffle = shuffle
        self.seed = seed

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        rng = random.Random(self.seed + int(time.time()) % 10000)
        shard_list = list(self.shards)
        if self.shuffle:
            rng.shuffle(shard_list)

        for shard_path in shard_list:
            with np.load(shard_path) as data:
                boards = data["boards"]  # (N, 8, 8, 18) uint8
                moves = data["moves"]    # (N,) int32
                indices = np.arange(len(moves))
                if self.shuffle:
                    np.random.shuffle(indices)
                for idx in indices:
                    yield (
                        torch.from_numpy(boards[idx]),
                        torch.tensor(int(moves[idx]), dtype=torch.long),
                    )


def build_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    max_steps: int,
    base_lr: float,
    min_lr: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup followed by cosine decay to min_lr."""
    min_ratio = min_lr / max(base_lr, 1e-12)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.inference_mode()
def evaluate_validation(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    max_batches: int = 100,
    amp_dtype: Optional[torch.dtype] = None,
) -> Dict[str, float]:
    """Compute validation cross-entropy loss, top-1, and top-5 move accuracy."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_top1 = 0
    total_top5 = 0
    total_samples = 0

    for batch_idx, (boards, targets) in enumerate(val_loader):
        if batch_idx >= max_batches:
            break
        boards = boards.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.amp.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=(amp_dtype is not None and device.type == "cuda"),
        ):
            logits = model(boards)
            loss = criterion(logits, targets)

        bs = targets.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs

        _, top5_preds = logits.topk(5, dim=-1)
        total_top1 += int((top5_preds[:, 0] == targets).sum().item())
        total_top5 += int((top5_preds == targets.unsqueeze(1)).any(dim=1).sum().item())

    model.train()
    denom = max(1, total_samples)
    return {
        "val_loss": total_loss / denom,
        "val_top1": total_top1 / denom,
        "val_top5": total_top5 / denom,
    }


def save_checkpoint_atomic(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: Optional[torch.amp.GradScaler],
    step: int,
    best_val_loss: float,
    model_cfg: ModelConfig,
) -> None:
    """Save checkpoint atomically so disconnects never corrupt latest.pt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".pt.tmp")
    payload = {
        "step": step,
        "best_val_loss": best_val_loss,
        "model_config": asdict(model_cfg),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
    }
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def train(
    config_path: str | Path = "src/config.yaml",
    data_dir: Optional[str | Path] = None,
    checkpoint_dir: Optional[str | Path] = None,
    logs_dir: Optional[str | Path] = None,
    arch_override: Optional[str] = None,
    size_override: Optional[str] = None,
    max_steps_override: Optional[int] = None,
    eval_elo: bool = False,
) -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    paths_cfg = cfg.get("paths", {})
    train_cfg = cfg.get("training", {})
    model_raw = cfg.get("model", {})

    data_root = Path(data_dir or paths_cfg.get("data_processed", "data/processed"))
    ckpt_root = Path(checkpoint_dir or paths_cfg.get("checkpoints", "checkpoints"))
    log_root = Path(logs_dir or paths_cfg.get("logs", "logs"))
    ckpt_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)

    seed = int(train_cfg.get("seed", 42))
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mp_mode = str(train_cfg.get("mixed_precision", "fp16")).lower()
    amp_dtype: Optional[torch.dtype] = None
    use_scaler = False
    if device.type == "cuda":
        if mp_mode == "fp16":
            amp_dtype = torch.float16
            use_scaler = True
        elif mp_mode == "bf16":
            amp_dtype = torch.bfloat16

    model_cfg = ModelConfig(
        architecture=arch_override or model_raw.get("architecture", "transformer"),
        size=size_override or model_raw.get("size", "10M"),
        dropout=float(model_raw.get("dropout", 0.1)),
    )
    model = build_policy_model(model_cfg).to(device)
    print(
        f"Model: {model_cfg.architecture} ({model_cfg.size}) | "
        f"Params: {count_parameters(model):,} | Device: {device} | AMP: {mp_mode}"
    )

    batch_size = int(train_cfg.get("batch_size", 256))
    grad_accum = int(train_cfg.get("grad_accum_steps", 4))
    lr = float(train_cfg.get("learning_rate", 3e-4))
    min_lr = float(train_cfg.get("min_lr", 1e-5))
    weight_decay = float(train_cfg.get("weight_decay", 0.01))
    warmup_steps = int(train_cfg.get("warmup_steps", 1000))
    max_steps = int(max_steps_override or train_cfg.get("max_steps", 50000))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    num_workers = int(train_cfg.get("num_workers", 2))

    ckpt_every_steps = int(train_cfg.get("checkpoint_interval_steps", 1000))
    ckpt_every_sec = float(train_cfg.get("checkpoint_interval_minutes", 15)) * 60.0
    eval_every_steps = int(train_cfg.get("eval_interval_steps", 1000))
    val_max_batches = int(train_cfg.get("val_max_batches", 100))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = build_cosine_warmup_scheduler(
        optimizer, warmup_steps, max_steps, lr, min_lr
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    criterion = nn.CrossEntropyLoss()

    start_step = 0
    best_val_loss = float("inf")
    latest_ckpt = ckpt_root / "latest.pt"
    if latest_ckpt.exists():
        print(f"Resuming from checkpoint: {latest_ckpt}")
        ckpt = torch.load(latest_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if use_scaler and ckpt.get("scaler_state_dict"):
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_step = int(ckpt["step"])
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        print(f"Resumed at step {start_step} (best_val_loss={best_val_loss:.4f})")

    train_ds = ShardedChessDataset(data_root / "train", shuffle=True, seed=seed)
    val_ds = ShardedChessDataset(data_root / "val", shuffle=False, seed=seed)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, num_workers=num_workers, pin_memory=(device.type == "cuda")
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, num_workers=0, pin_memory=(device.type == "cuda")
    )

    metrics_path = log_root / "train_metrics.jsonl"
    model.train()
    optimizer.zero_grad(set_to_none=True)

    step = start_step
    micro_step = 0
    running_loss = 0.0
    running_top1 = 0
    running_top5 = 0
    running_samples = 0
    last_ckpt_time = time.time()

    while step < max_steps:
        for boards, targets in train_loader:
            boards = boards.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=(amp_dtype is not None and device.type == "cuda"),
            ):
                logits = model(boards)
                loss = criterion(logits, targets) / grad_accum

            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            bs = targets.size(0)
            running_loss += float(loss.item()) * grad_accum * bs
            running_samples += bs
            with torch.no_grad():
                _, top5 = logits.topk(5, dim=-1)
                running_top1 += int((top5[:, 0] == targets).sum().item())
                running_top5 += int((top5 == targets.unsqueeze(1)).any(dim=1).sum().item())

            micro_step += 1
            if micro_step % grad_accum != 0:
                continue

            if use_scaler:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            if use_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            step += 1

            # Logging & validation
            if step % eval_every_steps == 0 or step == max_steps:
                train_loss = running_loss / max(1, running_samples)
                train_top1 = running_top1 / max(1, running_samples)
                train_top5 = running_top5 / max(1, running_samples)
                running_loss = running_top1 = running_top5 = running_samples = 0

                val_stats = evaluate_validation(
                    model, val_loader, device, max_batches=val_max_batches, amp_dtype=amp_dtype
                )
                record = {
                    "step": step,
                    "lr": scheduler.get_last_lr()[0],
                    "train_loss": round(train_loss, 4),
                    "train_top1": round(train_top1, 4),
                    "train_top5": round(train_top5, 4),
                    "val_loss": round(val_stats["val_loss"], 4),
                    "val_top1": round(val_stats["val_top1"], 4),
                    "val_top5": round(val_stats["val_top5"], 4),
                }
                with open(metrics_path, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps(record) + "\n")
                print(
                    f"[Step {step}/{max_steps}] "
                    f"train_loss={record['train_loss']:.4f} top1={record['train_top1']:.3f} | "
                    f"val_loss={record['val_loss']:.4f} top1={record['val_top1']:.3f} top5={record['val_top5']:.3f}"
                )

                if val_stats["val_loss"] < best_val_loss:
                    best_val_loss = val_stats["val_loss"]
                    save_checkpoint_atomic(
                        ckpt_root / "best.pt",
                        model, optimizer, scheduler, scaler if use_scaler else None,
                        step, best_val_loss, model_cfg,
                    )

            # Time-based or step-based checkpointing to Drive
            now = time.time()
            if (step % ckpt_every_steps == 0) or (now - last_ckpt_time >= ckpt_every_sec) or (step == max_steps):
                save_checkpoint_atomic(
                    latest_ckpt,
                    model, optimizer, scheduler, scaler if use_scaler else None,
                    step, best_val_loss, model_cfg,
                )
                if step % ckpt_every_steps == 0 or step == max_steps:
                    save_checkpoint_atomic(
                        ckpt_root / f"step_{step}.pt",
                        model, optimizer, scheduler, scaler if use_scaler else None,
                        step, best_val_loss, model_cfg,
                    )
                    if eval_elo:
                        from src.evaluate import run_evaluation

                        agent = PolicyAgent(model=model, device=device, name=f"Policy-step-{step}")
                        run_evaluation(agent, config_path=config_path, step=step)
                        model.train()
                last_ckpt_time = now

            if step >= max_steps:
                break


def main() -> None:
    parser = argparse.ArgumentParser(description="Train chess policy network.")
    parser.add_argument("--config", default="src/config.yaml")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--logs-dir", default=None)
    parser.add_argument("--arch", choices=["transformer", "resnet"], default=None)
    parser.add_argument("--size", choices=["10M", "25M", "50M"], default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--eval-elo", action="store_true")
    args = parser.parse_args()

    train(
        config_path=args.config,
        data_dir=args.data_dir,
        checkpoint_dir=args.checkpoint_dir,
        logs_dir=args.logs_dir,
        arch_override=args.arch,
        size_override=args.size,
        max_steps_override=args.max_steps,
        eval_elo=args.eval_elo,
    )


if __name__ == "__main__":
    main()
