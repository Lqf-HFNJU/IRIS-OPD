"""Multiple-choice accuracy and per-category accuracy.

Run with --predictions predictions.jsonl --data /path/to/benchmark --out scores.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluation import mcq
from evaluation.io import load_predictions, read_jsonl, records_path, write_metrics

COUNT = 1500


def load_records(data_dir):
    records = {}
    for row in read_jsonl(records_path(data_dir)):
        gold = row["gold"]
        records[str(row["id"])] = {
            "options": gold["options"],
            "answer": gold["answer"],
            "category": (row.get("meta") or {}).get("category"),
        }
    return records


def score(predictions, records):
    details, correct, unparsed = ([], 0, 0)
    by_category: dict[str, list[float]] = {}
    for rid, record in records.items():
        response = (predictions.get(rid) or {}).get("response", "")
        letter, method = mcq.parse(response, record["options"])
        hit = letter == record["answer"]
        correct += hit
        unparsed += mcq.unanswered(letter, method)
        details.append({"id": rid, "score": float(hit), "predicted": letter, "method": method})
        if record["category"]:
            by_category.setdefault(record["category"], []).append(float(hit))
    total = len(records)
    return (
        {
            "accuracy": 100.0 * correct / total if total else 0.0,
            "count": total,
            "unparsed": unparsed,
            "by_category": {k: 100.0 * sum(v) / len(v) for k, v in sorted(by_category.items())},
        },
        details,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--data", default="evaluation/data/mmstar")
    parser.add_argument("--out", help="directory for metrics.json (default: beside predictions)")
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
