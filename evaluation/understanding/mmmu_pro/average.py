"""Average Standard-CoT and Vision-CoT MMMU-Pro scores."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def aggregate(standard, vision):
    for expected, result in [("standard", standard), ("vision", vision)]:
        if result.get("setting") != expected or result.get("count") != 1730:
            raise ValueError(f"{expected}: expected a complete 1,730-record {expected} score")
        accuracy = float(result["accuracy"])
        if not math.isfinite(accuracy) or not 0 <= accuracy <= 100:
            raise ValueError(f"{expected}: accuracy must be a finite percentage")
    return {
        "benchmark": "MMMU-Pro",
        "accuracy": (float(standard["accuracy"]) + float(vision["accuracy"])) / 2,
        "aggregation": "arithmetic mean of Standard-CoT and Vision-CoT accuracy",
        "settings": {
            name: {"accuracy": result["accuracy"], "count": result["count"]}
            for name, result in [("standard", standard), ("vision", vision)]
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--standard", required=True, type=Path)
    parser.add_argument("--vision", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.standard.resolve() == args.vision.resolve():
        parser.error("Standard and Vision must be scored separately")
    result = aggregate(json.loads(args.standard.read_text()), json.loads(args.vision.read_text()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
