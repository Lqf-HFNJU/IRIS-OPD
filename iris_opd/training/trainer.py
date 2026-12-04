"""One FSDP training loop shared by OPD, SFT and KD."""

from datetime import timedelta
from functools import partial
import json
import os
from pathlib import Path
import random
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    BackwardPrefetch,
    MixedPrecision,
    ShardingStrategy,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    apply_activation_checkpointing,
    checkpoint_wrapper,
    CheckpointImpl,
)

from ..models.bagel import (
    build_model,
    BatchPreparer,
    fsdp_wrap_classes,
    activation_checkpoint_classes,
    vendor_modules,
)
from ..models.attention import configure_vision_attention
from .checkpoint import save_checkpoint, load_checkpoint, export_model
from .common import normalization_counts, learning_rate
from .ema import EMA


def build_distributed_model(config, device, rank):
    configure_vision_attention(
        vendor_modules()["siglip"], config.get("deterministic_vision_attention", False)
    )
    bundle = build_model(
        config["model"],
        init_device="cpu" if rank == 0 else "meta",
        dtype=torch.float32,
        load_weights=rank == 0,
        logits_chunk_size=config["logits_chunk_size"],
    )

    def initialize(module):
        tensors = list(module.parameters(recurse=False)) + list(module.buffers(recurse=False))
        if any(value.is_meta for value in tensors):
            module.to_empty(device=device, recurse=False)

    model = FSDP(
        bundle.model,
        auto_wrap_policy=partial(
            transformer_auto_wrap_policy, transformer_layer_cls=fsdp_wrap_classes()
        ),
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        device_id=device,
        use_orig_params=True,
        sync_module_states=True,
        param_init_fn=initialize,
        mixed_precision=MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            buffer_dtype=torch.bfloat16,
            cast_root_forward_inputs=False,
            cast_forward_inputs=False,
        ),
        backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
        forward_prefetch=False,
        limit_all_gathers=True,
    )
    classes = tuple(activation_checkpoint_classes())
    apply_activation_checkpointing(
        model,
        checkpoint_wrapper_fn=partial(
            checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT, preserve_rng_state=True
        ),
        check_fn=lambda module: isinstance(module, classes),
    )
    return model.train(), bundle


def train(config, datasets, output, resume=None):
    output = Path(output).resolve()
    if (output / "config.json").exists() and (
        resume is None or Path(resume).resolve().parent != output / "checkpoints"
    ):
        raise FileExistsError(
            f"Output already contains a run: {output}; use a new output directory "
            "or resume a checkpoint from this run"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA; use --check-data to inspect JSONL files on CPU")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", rank=rank, world_size=world_size, timeout=timedelta(minutes=60))
    try:
        for task in datasets:
            batch = config["batch_size"][task]
            if batch < world_size or batch % world_size:
                raise ValueError(
                    f"{task} batch_size={batch} must be divisible by WORLD_SIZE={world_size}"
                )
        seed = config["seed"] + rank
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if rank == 0:
            output.mkdir(parents=True, exist_ok=True)
        dist.barrier()
        model, bundle = build_distributed_model(config, device, rank)
        preparer = BatchPreparer(
            bundle,
            device=device,
            max_total_context=config["max_context_tokens"],
            max_target_tokens=config["max_response_tokens"],
            load_vae=bool(set(datasets) & {"G", "E"}),
            flow_time_sampling=config["flow_time_sampling"],
        )
        ctx = SimpleNamespace(
            config=config,
            datasets=datasets,
            model=model,
            bundle=bundle,
            preparer=preparer,
            device=device,
            rank=rank,
            world_size=world_size,
            output=output,
        )
        optimizer = torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad),
            lr=config["learning_rate"],
            betas=tuple(config["betas"]),
            weight_decay=config["weight_decay"],
            foreach=False,
        )
        ema = EMA(model, config["ema_decay"])
        start = load_checkpoint(ctx, optimizer, ema, resume) if resume else 0
        if rank == 0:
            (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        dist.barrier()
        if config["method"] == "sft":
            from .sft import SFT

            objective = SFT(ctx)
        elif config["method"] == "opd":
            from .opd import OPD

            objective = OPD(ctx)
        else:
            from .kd import KD

            objective = KD(ctx)
        if rank == 0:
            print(
                json.dumps(
                    {
                        "method": config["method"],
                        "tasks": list(datasets),
                        "records": {task: len(ds) for task, ds in datasets.items()},
                        "world_size": world_size,
                        "start_step": start,
                    }
                ),
                flush=True,
            )
        for step in range(start, config["steps"]):
            started = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            # With use_orig_params, FSDP retains flat gradient aliases until its
            # next forward/state_dict call. Release them before loading rollouts.
            for module in FSDP.fsdp_modules(model):
                if module._handle is not None:
                    module._handle._reset_flat_param_grad_info_if_needed()
            lr = learning_rate(
                step,
                config["steps"],
                config["learning_rate"],
                config["warmup_steps"],
                config["min_lr_ratio"],
            )
            for group in optimizer.param_groups:
                group["lr"] = lr
            batches = {
                task: ds.batch(step, config["batch_size"][task], rank, world_size)
                for task, ds in datasets.items()
            }
            prepared = objective.prepare(batches, step)
            counts = normalization_counts(prepared, device)
            losses = torch.zeros(3, dtype=torch.float64, device=device)
            invalid = torch.zeros((), dtype=torch.int64, device=device)
            for task, items in prepared.items():
                if counts[task] <= 0:
                    raise ValueError(f"{task} has no loss positions in this batch")
                objective.begin_task(task)
                for item in items:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss = objective.loss(item)
                    finite = torch.isfinite(loss.detach()).to(torch.int32)
                    dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                    if not finite.item():
                        raise FloatingPointError(f"Non-finite {task} loss at step {step}")
                    (loss * (item.count * world_size / counts[task])).backward()
                    losses["UGE".index(task)] += loss.detach().double() * item.count / counts[task]
                    if isinstance(item.teacher, dict) and not item.teacher.get("valid", True):
                        invalid += 1
                    item.teacher = None
                    del loss
                objective.end_task(task)
            norm = model.clip_grad_norm_(config["clip_grad_norm"])
            if not torch.isfinite(norm).item():
                raise FloatingPointError("Non-finite gradient norm; optimizer update skipped")
            optimizer.step()
            ema.update()
            dist.all_reduce(losses)
            dist.all_reduce(invalid)
            if rank == 0:
                metrics = {
                    "step": step + 1,
                    "learning_rate": lr,
                    "loss": {task: float(losses["UGE".index(task)]) for task in datasets},
                    "gradient_norm": float(norm),
                    "invalid_teacher_signals": int(invalid),
                    "seconds": time.monotonic() - started,
                }
                print(json.dumps(metrics), flush=True)
                with (output / "metrics.jsonl").open("a") as stream:
                    stream.write(json.dumps(metrics) + "\n")
            del prepared, batches
            if (step + 1) % config["save_every"] == 0 or step + 1 == config["steps"]:
                save_checkpoint(ctx, optimizer, ema, step + 1)
        export_model(ctx, ema)
        if hasattr(objective, "client"):
            objective.client.close()
    finally:
        dist.destroy_process_group()
