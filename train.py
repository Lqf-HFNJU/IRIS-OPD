#!/usr/bin/env python3
"""Train OPD, SFT or KD from prepared per-task JSONL files."""
import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path

from iris_opd.data import JsonlDataset


DEFAULTS = {
    "betas": [0.9, 0.95],
    "weight_decay": 0.01,
    "clip_grad_norm": 1.0,
    "warmup_steps": 3,
    "min_lr_ratio": 0.1,
    "max_context_tokens": 16384,
    "logits_chunk_size": 64,
    "flow_time_sampling": "inference_grid",
    "deterministic_vision_attention": True,
    "save_every": 100,
}


def resolve_config(config):
    """Fill shared defaults before applying command-line overrides."""
    config = deepcopy({**DEFAULTS, **config})
    if config.get("method") in ("opd", "kd"):
        config.setdefault("teachers", {"endpoints": {}})
    return config


def assignments(values, *, cast=str):
    result = {}
    for value in values or []:
        task, separator, item = value.partition("=")
        if separator != "=" or task not in {"U", "G", "E"} or not item:
            raise ValueError(f"Expected U=value, G=value or E=value; got {value!r}")
        result[task] = cast(item)
    return result


def validate_config(config):
    """Reject invalid training settings before allocating models or GPU state."""
    if not isinstance(config, dict):
        raise ValueError("The configuration must be a JSON object")
    allowed = set(DEFAULTS) | {
        "method", "model", "batch_size", "steps", "learning_rate", "ema_decay",
        "max_response_tokens", "seed", "state_source", "teachers",
    }
    unknown = set(config) - allowed
    if unknown:
        raise ValueError(f"Unknown configuration keys: {', '.join(sorted(unknown))}")
    method = config.get("method")
    if not isinstance(method, str) or method not in {"opd", "sft", "kd"}:
        raise ValueError("method must be opd, sft or kd")
    if not isinstance(config.get("model"), str) or not config["model"].strip():
        raise ValueError("model must be a nonempty checkpoint path")
    for key in (
        "steps",
        "save_every",
        "max_context_tokens",
        "max_response_tokens",
        "logits_chunk_size",
    ):
        if type(config.get(key)) is not int or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if not config["max_response_tokens"] <= config["max_context_tokens"] <= 32768:
        raise ValueError("Require max_response_tokens <= max_context_tokens <= 32768")
    for key in ("seed", "warmup_steps"):
        if type(config.get(key)) is not int or config[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    if config["seed"] >= 2**32:
        raise ValueError("seed must be smaller than 2**32")
    for key, zero_allowed in (
        ("learning_rate", False),
        ("weight_decay", True),
        ("clip_grad_norm", False),
    ):
        value = config.get(key)
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or value < 0
            or (not zero_allowed and value == 0)
        ):
            bound = "nonnegative" if zero_allowed else "positive"
            raise ValueError(f"{key} must be a finite {bound} number")
    for key, inclusive in (("ema_decay", False), ("min_lr_ratio", True)):
        value = config.get(key)
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or not (0 <= value <= 1 if inclusive else 0 < value < 1)
        ):
            interval = "[0, 1]" if inclusive else "(0, 1)"
            raise ValueError(f"{key} must be a finite number in {interval}")
    betas = config.get("betas")
    if (
        not isinstance(betas, (list, tuple))
        or len(betas) != 2
        or any(
            type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value < 1
            for value in betas
        )
    ):
        raise ValueError("betas must contain two finite numbers in [0, 1)")
    batches = config.get("batch_size")
    if (
        not isinstance(batches, dict)
        or not batches
        or set(batches) - {"U", "G", "E"}
        or any(type(value) is not int or value <= 0 for value in batches.values())
    ):
        raise ValueError("batch_size must map U, G or E to positive integers")
    if config.get("flow_time_sampling") not in ("continuous", "inference_grid"):
        raise ValueError("flow_time_sampling must be continuous or inference_grid")
    if type(config.get("deterministic_vision_attention", False)) is not bool:
        raise ValueError("deterministic_vision_attention must be a boolean")
    if method == "kd" and config.get("state_source") not in ("student", "target"):
        raise ValueError("KD requires state_source student or target")
    if method != "kd" and "state_source" in config:
        raise ValueError("state_source applies only to KD")
    if method == "sft" and "teachers" in config:
        raise ValueError("teachers applies only to OPD and KD")
    if method != "sft":
        teachers = config.get("teachers")
        if not isinstance(teachers, dict) or not isinstance(teachers.get("endpoints"), dict):
            raise ValueError("OPD and KD require a teachers.endpoints mapping")
        unknown = set(teachers) - {"endpoints", "understanding_model"}
        if unknown:
            raise ValueError(f"Unknown teachers keys: {', '.join(sorted(unknown))}")
        if "understanding_model" in teachers and (
            not isinstance(teachers["understanding_model"], str)
            or not teachers["understanding_model"].strip()
        ):
            raise ValueError("teachers.understanding_model must be a nonempty checkpoint path")
        for task, values in teachers["endpoints"].items():
            urls = [values] if isinstance(values, str) else values
            if (
                task not in {"U", "G", "E"}
                or not isinstance(urls, list)
                or not urls
                or any(not isinstance(url, str) or not url.strip() for url in urls)
            ):
                raise ValueError("Each teacher endpoint must be a nonempty URL or list of URLs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--understanding", type=Path, help="Prepared understanding JSONL")
    parser.add_argument("--generation", type=Path, help="Prepared generation JSONL")
    parser.add_argument("--editing", type=Path, help="Prepared editing JSONL")
    parser.add_argument("--model", help="BAGEL checkpoint directory")
    parser.add_argument("--output", type=Path, default=Path("outputs/train"))
    parser.add_argument("--resume", type=Path, help="Training checkpoint directory")
    parser.add_argument("--steps", type=int)
    parser.add_argument(
        "--batch-size", nargs="+", metavar="TASK=N", help="Global records per update"
    )
    parser.add_argument(
        "--teacher", nargs="+", metavar="TASK=URL", help="Use comma-separated URLs for replicas"
    )
    parser.add_argument(
        "--understanding-teacher", help="Local Qwen2.5-VL-72B checkpoint for the frozen head"
    )
    parser.add_argument(
        "--state-source",
        choices=("student", "target"),
        help="KD states: frozen student or prepared targets",
    )
    parser.add_argument(
        "--check-data",
        action="store_true",
        help="Validate JSONL fields and image paths without loading models",
    )
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if not isinstance(config, dict):
        parser.error("The configuration must be a JSON object")
    config = resolve_config(config)
    if args.model:
        config["model"] = args.model
    if args.steps is not None:
        config["steps"] = args.steps
    if args.state_source:
        if config.get("method") != "kd":
            parser.error("--state-source applies only to KD")
        config["state_source"] = args.state_source
    try:
        if not isinstance(config.get("batch_size"), dict):
            raise ValueError("batch_size must map task names to batch sizes")
        config["batch_size"].update(assignments(args.batch_size, cast=int))
        if args.teacher:
            if not isinstance(config.get("teachers", {}), dict):
                raise ValueError("teachers must be a configuration object")
            if not isinstance(config.get("teachers", {}).get("endpoints", {}), dict):
                raise ValueError("teachers.endpoints must be a mapping")
            config.setdefault("teachers", {}).setdefault("endpoints", {}).update(
                assignments(args.teacher, cast=lambda value: value.split(","))
            )
        if args.understanding_teacher:
            if not isinstance(config.get("teachers", {}), dict):
                raise ValueError("teachers must be a configuration object")
            config.setdefault("teachers", {})["understanding_model"] = args.understanding_teacher
        validate_config(config)
    except ValueError as error:
        parser.error(str(error))
    files = {
        task: getattr(args, name)
        for task, name in [("U", "understanding"), ("G", "generation"), ("E", "editing")]
        if getattr(args, name) is not None
    }
    if not files:
        parser.error("Provide at least one task JSONL file")
    required = config["method"] == "sft" or config.get("state_source") == "target"
    datasets = {
        task: JsonlDataset(path, task, require_targets=required, validate_images=args.check_data)
        for task, path in files.items()
    }
    try:
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
    except ValueError:
        parser.error("WORLD_SIZE must be a positive integer")
    if world_size <= 0:
        parser.error("WORLD_SIZE must be a positive integer")
    if config["seed"] + world_size > 2**32:
        parser.error("seed + WORLD_SIZE must not exceed 2**32")
    for task in datasets:
        batch = config["batch_size"].get(task)
        if type(batch) is not int or batch <= 0:
            parser.error(f"batch_size.{task} must be a positive integer")
        if batch % world_size:
            parser.error(f"batch_size.{task} must be divisible by WORLD_SIZE={world_size}")
    if "U" in datasets:
        samples_text = config["method"] == "opd" or (
            config["method"] == "kd" and config["state_source"] == "student"
        )
        for row in datasets["U"].records:
            cap = row.get("max_new_tokens")
            if cap is None and not samples_text:
                continue
            cap = config["max_response_tokens"] if cap is None else cap
            if cap > config["max_response_tokens"]:
                parser.error(f"{row['record_id']}: max_new_tokens exceeds max_response_tokens")
            if cap >= config["max_context_tokens"]:
                parser.error(
                    f"{row['record_id']}: the response limit must leave room for the input context"
                )
    if args.check_data:
        print(
            json.dumps(
                {
                    "method": config["method"],
                    "tasks": {
                        task: {
                            "path": str(ds.path),
                            "records": len(ds),
                            "batch_size": config["batch_size"][task],
                        }
                        for task, ds in datasets.items()
                    },
                },
                indent=2,
            )
        )
        return
    config["model"] = str(Path(config["model"]).expanduser().resolve())
    if config["method"] != "sft":
        teachers = config.get("teachers", {})
        for task in datasets:
            if not teachers.get("endpoints", {}).get(task):
                parser.error(f"Provide --teacher {task}=URL for {task} distillation")
        if "U" in datasets:
            if (
                not isinstance(teachers.get("understanding_model"), str)
                or not teachers["understanding_model"].strip()
            ):
                parser.error("Provide --understanding-teacher for the frozen vocabulary head")
            teachers["understanding_model"] = str(
                Path(teachers["understanding_model"]).expanduser().resolve()
            )
    from iris_opd.training.trainer import train

    train(config, datasets, args.output, args.resume)


if __name__ == "__main__":
    main()
