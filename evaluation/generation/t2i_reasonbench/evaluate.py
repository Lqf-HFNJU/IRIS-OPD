"""Evaluate T2I-ReasonBench's four reasoning dimensions."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path

from evaluation.io import load_results, read_jsonl, records_path, write_jsonl, write_metrics
from evaluation.judge import make_client
from .judge import evaluate_image
from .metrics import score
from .prompts import TURNS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", help="JSONL records with meta.dimension and meta.criteria")
    parser.add_argument("--images", type=Path)
    parser.add_argument(
        "--api-base", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:18437/v1")
    )
    parser.add_argument("--api-key")
    parser.add_argument("--judge-model", default="Qwen2.5-VL-72B-Instruct")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--expect", type=int, default=800, help="Expected items; 0 permits a subset"
    )
    args = parser.parse_args()
    if args.results:
        rows = load_results(args.results)
    else:
        if not args.data or not args.images:
            parser.error("--data and --images are required")
        records = list(read_jsonl(records_path(args.data)))
        if not records or (args.expect and len(records) != args.expect):
            raise ValueError(f"Expected {args.expect or 'nonempty'} items, found {len(records)}")
        if len({str(r["id"]) for r in records}) != len(records):
            raise ValueError("Duplicate record IDs")
        for record in records:
            if len(record["outputs"]) != 1:
                raise ValueError(f"{record['id']}: expected one generated image")
            if not (args.images / record["outputs"][0]).is_file():
                raise FileNotFoundError(args.images / record["outputs"][0])
            metadata = record["meta"]
            if metadata["dimension"] not in TURNS or not all(
                key in metadata["criteria"] for key in TURNS[metadata["dimension"]]
            ):
                raise ValueError(f"{record['id']}: missing reasoning dimension or criteria")
        client = make_client(args.api_key, args.api_base)

        def one(record):
            return evaluate_image(
                client, args.judge_model, record, args.images / record["outputs"][0]
            )

        try:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                rows = list(pool.map(one, records))
        finally:
            client.close()
        write_jsonl(args.out / "results.jsonl", rows)
    if not rows or (args.expect and len(rows) != args.expect):
        raise ValueError(f"Expected {args.expect or 'nonempty'} items, found {len(rows)}")
    metrics, details = score(rows)
    write_metrics(args.out, metrics, details)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
