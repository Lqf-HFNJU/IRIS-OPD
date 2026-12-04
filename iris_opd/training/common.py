"""Shared record losses and normalization."""
from dataclasses import dataclass
import math

import torch
import torch.distributed as dist


@dataclass
class TrainingRecord:
    row: dict
    seed: int
    count: int
    trajectory: object = None
    teacher: object = None


def record_seed(base, step, task, position, world_size=1, rank=0):
    """Independent numeric seeds for model randomness."""
    return int(base + step * 1_000_003 + "UGE".index(task) * 10_007
               + (position * world_size + rank) * 101)


def normalization_counts(records, device):
    # Text positions and image patches are separate denominators; G/E share one.
    counts = torch.tensor([
        sum(item.count for item in records.get("U", [])),
        sum(item.count for task in ("G", "E") for item in records.get(task, [])),
    ], dtype=torch.float64, device=device)
    if dist.is_initialized():
        dist.all_reduce(counts)
    return {"U": int(counts[0]), "G": int(counts[1]), "E": int(counts[1])}


def learning_rate(step, steps, peak, warmup=3, minimum_ratio=0.1):
    if step < warmup:
        return peak * (step + 1) / max(1, warmup)
    fraction = (step - warmup) / max(1, steps - warmup - 1)
    return peak * (minimum_ratio + (1 - minimum_ratio) * 0.5
                   * (1 + math.cos(math.pi * min(1.0, fraction))))
