"""Read RISEBench-360 annotations and retain all judge routing fields."""

import argparse
import json
import os
from pathlib import Path

from evaluation.io import write_jsonl


def prepare(source, annotations, output, seed=42, limit=None):
    source, output = Path(source).resolve(), Path(output).resolve()
    items = json.loads(Path(annotations).read_text(encoding="utf-8"))
    rows = []
    for item in items:
        image = source / item["image"]
        if not image.is_file():
            raise FileNotFoundError(image)
        meta = {"category": item["category"], "subtask": item.get("subtask"), "item": item}
        if item.get("reference_img"):
            reference = source / item["reference_img"]
            if not reference.is_file():
                raise FileNotFoundError(reference)
            meta["judge_images"] = {"reference_img": os.path.relpath(reference, output.parent)}
        identifier = str(item["index"])
        rows.append({
            "id": identifier,
            "prompt": item["instruction"],
            "source": os.path.relpath(image, output.parent),
            "outputs": [f"{identifier}.png"],
            "seeds": [seed + len(rows)],
            "meta": meta,
        })
        if limit is not None and len(rows) >= limit:
            break
    if not rows:
        raise ValueError("The RISE annotations contain no records")
    write_jsonl(output, rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("evaluation/data/rise/raw/data"))
    parser.add_argument("--annotations", type=Path, help="Defaults to datav2_total_w_subtask.json beside SOURCE")
    parser.add_argument("--out", type=Path, default=Path("evaluation/data/rise/records.jsonl"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.seed < 0 or (args.limit is not None and args.limit < 1):
        parser.error("--seed must be nonnegative and --limit must be positive")
    annotations = args.annotations or args.source.parent / "datav2_total_w_subtask.json"
    rows = prepare(args.source, annotations, args.out, args.seed, args.limit)
    print(f"{len(rows)} records: {args.out}")


if __name__ == "__main__":
    main()
