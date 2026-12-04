"""Read official DPG-Bench prompt files and validate their question IDs."""

import argparse
import csv
from pathlib import Path
from evaluation.io import write_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Official dpg_bench directory")
    parser.add_argument("--out", default="evaluation/data/dpg/records.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    with (args.source / "dpg_bench.csv").open(encoding="utf-8", newline="") as stream:
        identifiers = {row["item_id"] for row in csv.DictReader(stream)}
    prompts = {path.stem: path.read_text(encoding="utf-8").strip()
               for path in (args.source / "prompts").glob("*.txt")}
    if identifiers != prompts.keys() or any(not text for text in prompts.values()):
        raise ValueError("DPG prompt files and question IDs must match and be nonempty")
    if not prompts:
        raise ValueError("Empty DPG metadata")
    records = [{"id": identifier, "prompt": prompts[identifier],
                "outputs": [f"{identifier}_{sample}.png" for sample in range(4)],
                "seeds": [args.seed + index * 4 + sample for sample in range(4)], "meta": {}}
               for index, identifier in enumerate(sorted(prompts))]
    write_jsonl(args.out, records)
    print(f"{len(records)} records written to {args.out}")


if __name__ == "__main__":
    main()
