"""OCRBench task-specific text matching.

Run with --predictions predictions.jsonl --data /path/to/benchmark --out scores.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from evaluation.io import load_predictions, read_jsonl, records_path, write_metrics

COUNT = 1000
HANDWRITTEN = "Handwritten Mathematical Expression Recognition"


def answer_region(response: str) -> str:
    return response.rsplit("</think>", 1)[-1].strip() if "</think>" in response else response


def load_records(data_dir):
    records = {}
    for row in read_jsonl(records_path(data_dir)):
        gold = row["gold"]
        records[str(row["id"])] = {"answers": gold["answers"], "category": gold["category"]}
    return records


def score(predictions, records):
    details, by_category = ([], defaultdict(int))
    for rid, record in records.items():
        predict = answer_region((predictions.get(rid) or {}).get("response", ""))
        category = record["category"]
        hit = 0
        for answer in record["answers"]:
            if category == HANDWRITTEN:
                a = answer.strip().replace("\n", " ").replace(" ", "")
                p = predict.strip().replace("\n", " ").replace(" ", "")
            else:
                a = answer.lower().strip().replace("\n", " ")
                p = predict.lower().strip().replace("\n", " ")
            if a in p:
                hit = 1
                break
        by_category[category] += hit
        details.append({"id": rid, "score": float(hit), "category": category})
    return (
        {
            "final_score": sum((r["score"] for r in details)),
            "count": len(details),
            "by_category": dict(by_category),
        },
        details,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--data", default="evaluation/data/ocrbench")
    parser.add_argument("--out")
    parser.add_argument("--allow-subset", action="store_true",
                        help="Score only the supplied records and label the result as a subset")
    args = parser.parse_args()
    records = load_records(args.data)
    if not records:
        parser.error("The data file contains no records")
    predictions = load_predictions(args.predictions, expected=len(records) if args.allow_subset else COUNT)
    if set(predictions) != set(records):
        raise ValueError("Prediction IDs must exactly match the benchmark records")
    metrics, details = score(predictions, records)
    out = Path(args.out or Path(args.predictions).parent / "scores")
    metrics["evaluation_scope"] = "subset" if args.allow_subset else "full"
    metrics["benchmark_size"] = COUNT
    write_metrics(out, metrics, details)
    print(json.dumps({k: v for k, v in metrics.items() if not isinstance(v, dict)}, indent=1))
    print(f"-> {out}/metrics.json")


if __name__ == "__main__":
    main()
