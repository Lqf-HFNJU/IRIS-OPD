"""Save FSDP training state and portable BAGEL inference weights."""
from contextlib import nullcontext
import json
from pathlib import Path
import random
import shutil

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.fsdp import (FullyShardedDataParallel as FSDP,
    FullStateDictConfig, ShardedStateDictConfig, StateDictType)


def collect_weights(model, *, rank0_only=True):
    offload = next(model.parameters()).device.type != "cpu"
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT,
                             FullStateDictConfig(offload_to_cpu=offload, rank0_only=rank0_only)):
        state = model.state_dict()
    for name, value in state.items():
        state[name] = value.to(torch.bfloat16) if value.is_floating_point() else value
    return state


def save_checkpoint(context, optimizer, ema, step):
    path = context.output / "checkpoints" / f"step_{step:06d}"
    temporary = path.with_name(path.name + ".writing")
    if context.rank == 0:
        temporary.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    with FSDP.state_dict_type(context.model, StateDictType.SHARDED_STATE_DICT,
                             ShardedStateDictConfig(offload_to_cpu=True)):
        state = context.model.state_dict()
    optimizer_state = optimizer.state_dict()
    optimizer_state["state"] = {
        key: {k: v.cpu() if torch.is_tensor(v) else v for k, v in values.items()}
        for key, values in optimizer_state["state"].items()}
    torch.save({"model": state, "optimizer": optimizer_state, "ema": ema.state_dict(),
                "step": step, "world_size": context.world_size,
                "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(),
                        "numpy": np.random.get_state(), "python": random.getstate()}},
               temporary / f"rank_{context.rank:05d}.pt")
    dist.barrier()
    if context.rank == 0:
        metadata = {"step": step, "world_size": context.world_size, "config": context.config,
                    "data": {task: {"path": str(ds.path), "records": len(ds)}
                             for task, ds in context.datasets.items()}}
        (temporary / "checkpoint.json").write_text(json.dumps(metadata, indent=2) + "\n")
        temporary.rename(path)
    dist.barrier()
    return path


def load_checkpoint(context, optimizer, ema, path):
    path = Path(path)
    metadata = json.loads((path / "checkpoint.json").read_text())
    if metadata["world_size"] != context.world_size:
        raise ValueError("Resume requires the same world size and rank layout")
    if metadata["config"] != context.config:
        raise ValueError("Resume requires the same training configuration")
    data = {task: {"path": str(ds.path), "records": len(ds)} for task, ds in context.datasets.items()}
    if metadata["data"] != data:
        raise ValueError("Resume dataset paths or record counts have changed")
    state = torch.load(path / f"rank_{context.rank:05d}.pt", map_location="cpu", weights_only=False)
    if state["step"] != metadata["step"] or state["world_size"] != context.world_size:
        raise ValueError("Incomplete or mismatched checkpoint shard")
    with FSDP.state_dict_type(context.model, StateDictType.SHARDED_STATE_DICT,
                             ShardedStateDictConfig(offload_to_cpu=True)):
        context.model.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    ema.load_state_dict(state["ema"])
    torch.set_rng_state(state["rng"]["torch"])
    torch.cuda.set_rng_state(state["rng"]["cuda"])
    np.random.set_state(state["rng"]["numpy"])
    random.setstate(state["rng"]["python"])
    dist.barrier()
    return int(state["step"])


def export_model(context, ema):
    from safetensors.torch import save_file
    with ema.apply() if ema is not None else nullcontext():
        state = collect_weights(context.model)
    if context.rank == 0:
        output = context.output / "export"
        output.mkdir(parents=True, exist_ok=True)
        temporary = output / "ema.safetensors.tmp"
        save_file({name: value.contiguous() for name, value in state.items()}, str(temporary))
        temporary.replace(output / "ema.safetensors")
        for source in Path(context.config["model"]).iterdir():
            if source.is_file() and (source.suffix in {".json", ".txt", ".model"}
                                     or source.name == "ae.safetensors"):
                shutil.copyfile(source, output / source.name)
    dist.barrier()
