"""Convert downloaded WISE-Verified annotations into inference records."""

import argparse
from pathlib import Path
from evaluation.io import write_jsonl
from .evaluate import load_metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("evaluation/data/wise"))
    parser.add_argument("--out", default="evaluation/data/wise/records.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    metadata = load_metadata(args.source)
    rows = [{"id": identifier, "prompt": metadata[identifier][1]["Prompt"],
             "outputs": [f"{identifier}.png"], "seeds": [args.seed + index],
             "meta": {"prompt_id": int(identifier)}}
            for index, identifier in enumerate(sorted(metadata, key=lambda key: (metadata[key][0], int(key))))]
    if not rows:
        raise ValueError("Empty WISE-Verified metadata")
    write_jsonl(args.out, rows)
    print(f"{len(rows)} records written to {args.out}")


if __name__ == "__main__":
    main()
