"""Run BAGEL using the inference settings in a benchmark's directory."""

import argparse
import json
from pathlib import Path

from evaluation.io import read_jsonl, records_path, resolve_asset

ROOT = Path(__file__).resolve().parent
CONFIGS = {path.parent.name: path for path in ROOT.glob("*/*/inference.json")}


def understanding_input(row):
    """Preserve image order and numbered references in interleaved questions."""
    if "messages" not in row:
        return row.get("images", []), row["prompt"]
    images, text = [], []
    for message in row["messages"]:
        if message["type"] == "image":
            images.append(row["images"][message["ref"]])
            text.append(f"<image {len(images)}>")
        else:
            text.append(message["text"])
    leading = 0
    for message in row["messages"]:
        if message["type"] != "image":
            break
        leading += 1
    if leading == len(images):
        text = [message["text"] for message in row["messages"] if message["type"] == "text"]
    return images, "".join(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument(
        "--data", required=True, help="JSONL file or directory containing records.jsonl"
    )
    parser.add_argument("--benchmark", required=True, choices=sorted(CONFIGS))
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-new-tokens", type=int, help="Override the benchmark's text budget")
    parser.add_argument("--think", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--seed", type=int, default=0, help="Base seed for understanding records")
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1 or not 0 <= args.worker < args.workers:
        parser.error("--worker must be in [0, --workers)")
    if args.max_new_tokens is not None and args.max_new_tokens <= 0:
        parser.error("--max-new-tokens must be positive")
    config = json.loads(CONFIGS[args.benchmark].read_text())
    task, options = config["task"], dict(config["options"])
    if task not in {"understanding", "generation", "editing"}:
        parser.error(f"Invalid task in {args.benchmark}/inference.json: {task}")
    if args.think is not None:
        options["think"] = args.think
    if args.max_new_tokens is not None:
        options["max_new_tokens"] = args.max_new_tokens
    if options.get("preset") == "gedit" and options.get("think"):
        parser.error("The GEdit serial image-conditioning preset requires --no-think")

    source = records_path(args.data)
    rows = list(read_jsonl(source))
    if not rows:
        parser.error("The benchmark data file is empty")
    ids = [str(row["id"]) for row in rows]
    if len(set(ids)) != len(ids):
        parser.error("Benchmark record ids must be unique")
    if task != "understanding":
        outputs = set()
        for row in rows:
            if not row.get("outputs") or len(row["outputs"]) != len(row.get("seeds", [])):
                parser.error(f"{row['id']}: provide one seed for each output filename")
            for name in row["outputs"]:
                path = Path(name)
                if path.is_absolute() or ".." in path.parts:
                    parser.error("Output filenames must stay inside the images directory")
                if path.as_posix() in outputs:
                    parser.error(f"Duplicate image output: {name}")
                outputs.add(path.as_posix())
    rows = [(index, row) for index, row in enumerate(rows) if index % args.workers == args.worker]
    if not rows:
        parser.error("This worker has no records; use fewer workers")

    from iris_opd.inference import BAGELInference

    model = BAGELInference(args.model_path, args.device, understanding_only=task == "understanding")
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    name = "predictions.jsonl" if args.workers == 1 else f"predictions-{args.worker:04d}.jsonl"
    with (output / name).open("w", encoding="utf-8") as stream:
        for index, row in rows:
            prediction = {"record_id": row["id"]}
            if task == "understanding":
                refs, prompt = understanding_input(row)
                result = model.understand(
                    [resolve_asset(source, ref) for ref in refs],
                    prompt,
                    seed=int(row.get("seed", args.seed + index)),
                    **options,
                )
                prediction.update(
                    response=result.text,
                    thinking=result.thinking,
                    output_tokens=result.output_tokens,
                    finish_reason=(
                        "length" if result.output_tokens == options["max_new_tokens"] else "stop"
                    ),
                )
            else:
                thoughts = []
                for filename, seed in zip(row["outputs"], row["seeds"]):
                    if task == "generation":
                        result = model.generate(row["prompt"], seed=seed, **options)
                    else:
                        refs = row.get("sources") or row.get("images") or [row["source"]]
                        result = model.edit(
                            [resolve_asset(source, ref) for ref in refs],
                            row["prompt"],
                            seed=seed,
                            **options,
                        )
                    path = output / "images" / filename
                    path.parent.mkdir(parents=True, exist_ok=True)
                    result.image.convert("RGB").save(path)
                    thoughts.append(result.thinking)
                prediction.update(outputs=row["outputs"], seeds=row["seeds"], think_text=thoughts)
            stream.write(json.dumps(prediction, ensure_ascii=False) + "\n")
            stream.flush()
    print(output / name)


if __name__ == "__main__":
    main()
