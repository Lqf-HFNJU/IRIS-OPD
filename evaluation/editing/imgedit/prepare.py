"""Convert ImgEdit Basic annotations without copying the downloaded images."""

import argparse
import json
import os
from pathlib import Path

from evaluation.io import write_jsonl


def prepare(source, annotations, output, seed=42, limit=None):
    source, output = Path(source).resolve(), Path(output).resolve()
    items = json.loads(Path(annotations).read_text(encoding="utf-8"))
    rows = []
    for identifier, item in items.items():
        image = source / item["id"]
        if not image.is_file():
            raise FileNotFoundError(image)
        rows.append({
            "id": str(identifier),
            "prompt": item["prompt"],
            "source": os.path.relpath(image, output.parent),
            "outputs": [f"{identifier}.png"],
            "seeds": [seed + len(rows)],
            "meta": {"edit_type": item["edit_type"]},
        })
        if limit is not None and len(rows) >= limit:
            break
    if not rows:
        raise ValueError("The ImgEdit annotations contain no records")
    write_jsonl(output, rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("evaluation/data/imgedit/raw/Benchmark/singleturn"))
    parser.add_argument("--annotations", type=Path, help="Defaults to SOURCE/singleturn.json")
    parser.add_argument("--out", type=Path, default=Path("evaluation/data/imgedit/records.jsonl"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.seed < 0 or (args.limit is not None and args.limit < 1):
        parser.error("--seed must be nonnegative and --limit must be positive")
    annotations = args.annotations or args.source / "singleturn.json"
    rows = prepare(args.source, annotations, args.out, args.seed, args.limit)
    print(f"{len(rows)} records: {args.out}")


if __name__ == "__main__":
    main()
