"""Evaluate WISE-Verified with its binary knowledge-correctness protocol."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path

from evaluation.io import load_results, read_jsonl, records_path, write_jsonl, write_metrics
from evaluation.judge import make_client
from .judge import evaluate_image
from .metrics import score

SUBSETS = ("cultural_common_sense", "spatio-temporal_reasoning", "natural_science")


def load_metadata(directory):
    result = {}
    for subset in SUBSETS:
        path = Path(directory) / f"{subset}_verified.json"
        if not path.is_file():
            raise FileNotFoundError(
                f"{path}; first run python -m evaluation.generation.wise.download"
            )
        for row in json.loads(path.read_text(encoding="utf-8")):
            identifier = str(row["prompt_id"])
            if identifier in result:
                raise ValueError(f"Duplicate WISE annotation: {identifier}")
            result[identifier] = (subset, row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", help="JSONL records with id and one output image")
    parser.add_argument("--images", type=Path)
    parser.add_argument("--metadata-dir", type=Path, default=Path("evaluation/data/wise"))
    parser.add_argument("--protocol", type=Path, help="Defaults to metadata-dir/protocol.txt")
    parser.add_argument(
        "--api-base", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:18436/v1")
    )
    parser.add_argument("--api-key")
    parser.add_argument("--judge-model", default="Qwen3.5-35B-A3B")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--expect", type=int, default=1000, help="Expected items; 0 permits a subset"
    )
    args = parser.parse_args()
    if args.results:
        rows = load_results(args.results)
    else:
        if not args.data or not args.images:
            parser.error("--data and --images are required")
        metadata = load_metadata(args.metadata_dir)
        protocol = (args.protocol or args.metadata_dir / "protocol.txt").read_text(encoding="utf-8")
        records = list(read_jsonl(records_path(args.data)))
        if not records or (args.expect and len(records) != args.expect):
            raise ValueError(f"Expected {args.expect or 'nonempty'} items, found {len(records)}")
        if len({str(r["id"]) for r in records}) != len(records):
            raise ValueError("Duplicate record IDs")
        for record in records:
            if str(record["id"]) not in metadata:
                raise ValueError(f"{record['id']}: missing WISE annotation")
            if len(record["outputs"]) != 1:
                raise ValueError(f"{record['id']}: expected one generated image")
            if not (args.images / record["outputs"][0]).is_file():
                raise FileNotFoundError(args.images / record["outputs"][0])
        client = make_client(args.api_key, args.api_base)

        def one(record):
            image = args.images / record["outputs"][0]
            subset, annotation = metadata[str(record["id"])]
            result = evaluate_image(
                client, args.judge_model, annotation, image, protocol, args.timeout
            )
            return {"id": str(record["id"]), "subset": subset, **result}

        try:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                rows = list(pool.map(one, records))
        finally:
            client.close()
        rows.sort(key=lambda row: int(row["id"]))
        write_jsonl(args.out / "results.jsonl", rows)
    if not rows or (args.expect and len(rows) != args.expect):
        raise ValueError(f"Expected {args.expect or 'nonempty'} items, found {len(rows)}")
    metrics, details = score(rows)
    write_metrics(args.out, metrics, details)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
