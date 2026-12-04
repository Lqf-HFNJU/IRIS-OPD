"""Convert the official GenEval metadata into inference records."""

import argparse
from evaluation.io import read_jsonl, write_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Official evaluation_metadata.jsonl")
    parser.add_argument("--out", default="evaluation/data/geneval/records.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rows = []
    for index, metadata in enumerate(read_jsonl(args.source)):
        identifier = f"{index:05d}"
        if not metadata.get("prompt") or not metadata.get("include") or not metadata.get("tag"):
            raise ValueError(f"Invalid GenEval metadata at row {index + 1}")
        rows.append({"id": identifier, "prompt": metadata["prompt"],
                     "outputs": [f"{identifier}_{sample}.png" for sample in range(4)],
                     "seeds": [args.seed + index * 4 + sample for sample in range(4)], "meta": metadata})
    if not rows:
        raise ValueError("Empty GenEval metadata")
    write_jsonl(args.out, rows)
    print(f"{len(rows)} records written to {args.out}")


if __name__ == "__main__":
    main()
