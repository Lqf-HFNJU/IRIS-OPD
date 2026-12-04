"""Shared command-line options and output writing for the three demos."""

import argparse
import json
from pathlib import Path


def parser(description):
    result = argparse.ArgumentParser(description=description)
    result.add_argument("--model-path", required=True, help="BAGEL or exported IRIS-OPD checkpoint")
    result.add_argument("--device", default="cuda:0")
    prompt = result.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--prompt", help="question or instruction text")
    prompt.add_argument("--prompt-file", type=Path, help="UTF-8 question or instruction file")
    result.add_argument(
        "--think", action="store_true", help="generate reasoning before the answer or image"
    )
    result.add_argument("--seed", type=int, default=0)
    result.add_argument("--max-new-tokens", type=int, default=2048)
    result.add_argument("--output", required=True, help="output directory")
    return result


def validate_args(command, args):
    if args.prompt_file is not None:
        try:
            args.prompt = args.prompt_file.read_text(encoding="utf-8").rstrip("\r\n")
        except (OSError, UnicodeError) as error:
            command.error(f"Cannot read --prompt-file {args.prompt_file}: {error}")
        if not args.prompt.strip():
            command.error("--prompt-file must contain a question or instruction")
    if args.max_new_tokens < 1:
        command.error("--max-new-tokens must be a positive integer")
    if hasattr(args, "steps") and args.steps < 2:
        command.error("--steps must be at least 2")
    if hasattr(args, "resolution") and (
        args.resolution % 16 or not 16 <= args.resolution <= 1024
    ):
        command.error("--resolution must be a multiple of 16 between 16 and 1024")


def save(result, directory):
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    record = {
        "text": result.text,
        "thinking": result.thinking,
        "output_tokens": result.output_tokens,
    }
    if result.image is not None:
        result.image.save(path / "image.png")
        record["image"] = "image.png"
    else:
        (path / "image.png").unlink(missing_ok=True)
    if result.text:
        (path / "answer.txt").write_text(result.text, encoding="utf-8")
        print(result.text)
    else:
        (path / "answer.txt").unlink(missing_ok=True)
    (path / "result.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Output: {path}")
