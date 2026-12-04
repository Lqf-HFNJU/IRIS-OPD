"""Response-token and image-velocity objectives and the training rollout schedule."""

from __future__ import annotations
import math
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

ROLLOUT_GRID_STEPS = 25
ROLLOUT_GRID_SHIFT = 3.0


def jsd_from_logits(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    if student.shape != teacher.shape or student.shape[-1] < 2:
        raise ValueError("JSD requires matching [..., vocabulary] tensors")
    log_p = student.float().log_softmax(-1)
    log_q = teacher.detach().float().log_softmax(-1)
    log_m = torch.logaddexp(log_p, log_q) - math.log(2.0)
    return 0.5 * ((log_p.exp() * (log_p - log_m)).sum(-1) + (log_q.exp() * (log_q - log_m)).sum(-1))


def response_cross_entropy(hidden, labels, head, chunk_size=64):
    if hidden.shape[0] != labels.numel() or labels.numel() == 0 or chunk_size < 1:
        raise ValueError("CE needs nonempty aligned hidden/labels and positive chunk size")

    def chunk(h, ids):
        return F.cross_entropy(head(h).float(), ids, reduction="sum")

    losses = []
    for start in range(0, labels.numel(), chunk_size):
        h, ids = (hidden[start : start + chunk_size], labels[start : start + chunk_size])
        losses.append(
            checkpoint(chunk, h, ids, use_reentrant=False)
            if torch.is_grad_enabled()
            else chunk(h, ids)
        )
    return torch.stack(losses).sum() / labels.numel()


def velocity_mse(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    if student.shape != teacher.shape or student.numel() == 0:
        raise ValueError("Nonempty, matching velocity tensors required")
    return (student.float() - teacher.detach().float()).square().mean()


def reachable_sigma_grid(*, device=None) -> torch.Tensor:
    return sigma_grid(steps=ROLLOUT_GRID_STEPS, shift=ROLLOUT_GRID_SHIFT, device=device)[
        :ROLLOUT_GRID_STEPS
    ]


def sigma_grid(steps: int = 25, shift: float = 3.0, *, device=None) -> torch.Tensor:
    if steps < 1 or shift <= 0:
        raise ValueError("Positive step count and shift required")
    t = torch.linspace(1, 0, steps + 1, dtype=torch.float32, device=device)
    return shift * t / (1 + (shift - 1) * t)


def euler_step(
    state: torch.Tensor, velocity: torch.Tensor, sigma: torch.Tensor, next_sigma: torch.Tensor
) -> torch.Tensor:
    return state.float() - velocity * (sigma.float() - next_sigma.float())


def chunked_jsd(
    student_hidden, teacher_hidden, student_head_weight, teacher_head_weight, chunk_size=64
):
    """Full shared-vocabulary JSD, with separate student and frozen teacher heads."""
    if student_hidden.shape[0] != teacher_hidden.shape[0] or not student_hidden.shape[0]:
        raise ValueError("JSD needs nonempty, row-aligned response hidden states")
    if teacher_hidden.requires_grad or teacher_head_weight.requires_grad:
        raise ValueError("Teacher hidden states and head must be detached")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")

    def chunk(student, teacher):
        with torch.no_grad():
            log_q = (
                F.linear(teacher.to(teacher_head_weight.dtype), teacher_head_weight)
                .float()
                .log_softmax(-1)
            )
        log_p = F.linear(student, student_head_weight).float().log_softmax(-1)
        if log_p.shape != log_q.shape:
            raise ValueError("Student and teacher vocabularies differ")
        log_m = torch.logaddexp(log_p, log_q) - math.log(2.0)
        return 0.5 * ((log_p.exp() * (log_p - log_m)).sum() + (log_q.exp() * (log_q - log_m)).sum())

    parts = []
    for start in range(0, student_hidden.shape[0], chunk_size):
        student = student_hidden[start : start + chunk_size]
        teacher = teacher_hidden[start : start + chunk_size]
        parts.append(
            checkpoint(chunk, student, teacher, use_reentrant=False)
            if torch.is_grad_enabled()
            else chunk(student, teacher)
        )
    return torch.stack(parts).sum() / student_hidden.shape[0]
