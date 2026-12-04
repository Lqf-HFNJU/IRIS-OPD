"""Read BAGEL KRIS annotations with the original category images and references."""

import argparse
import json
import os
from pathlib import Path

from evaluation.io import write_jsonl


def prepare(source, output, seed=42, limit=None, annotations=None):
    source, output = Path(source).resolve(), Path(output).resolve()
    annotations = Path(annotations) if annotations else source.parent / "final_data.json"
    items = json.loads(annotations.read_text(encoding="utf-8"))
    rows = []
    for item in items:
        category, identifier = item["type"], str(item["id"])
        names = item["ori_img"] if isinstance(item["ori_img"], list) else [item["ori_img"]]
        paths = [source / category / name for name in names]
        if item.get("gt_img"):
            paths.append(source / category / item["gt_img"])
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(path)
        inputs = [os.path.relpath(source / category / name, output.parent) for name in names]
        meta = {"type": category, "ori_names": names, "item": item}
        if item.get("gt_img"):
            meta["judge_images"] = {"gt": os.path.relpath(source / category / item["gt_img"], output.parent)}
        row = {
            "id": f"{category}/{identifier}",
            "prompt": item["ins_en"],
            "source": inputs[0],
            "outputs": [f"{category}__{identifier}.png"],
            "seeds": [seed + len(rows)],
            "meta": meta,
        }
        if len(inputs) > 1:
            row["sources"] = inputs
        rows.append(row)
        if limit is not None and len(rows) >= limit:
            break
    if not rows:
        raise ValueError("The KRIS annotations contain no records")
    write_jsonl(output, rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("evaluation/data/kris/raw/KRIS_Bench"))
    parser.add_argument("--annotations", type=Path, help="Defaults to final_data.json beside SOURCE")
    parser.add_argument("--out", type=Path, default=Path("evaluation/data/kris/records.jsonl"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.seed < 0 or (args.limit is not None and args.limit < 1):
        parser.error("--seed must be nonnegative and --limit must be positive")
    rows = prepare(args.source, args.out, args.seed, args.limit, args.annotations)
    print(f"{len(rows)} records: {args.out}")


if __name__ == "__main__":
    main()
