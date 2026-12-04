"""Macro accuracy over visual subtasks.

Run with --predictions predictions.jsonl --data /path/to/benchmark --out scores.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluation import mcq
from evaluation.io import load_predictions, read_jsonl, records_path, write_metrics

COUNT = 1901
SUBTASKS = 14


def load_records(data_dir):
    records = {}
    for row in read_jsonl(records_path(data_dir)):
        gold = row["gold"]
        records[str(row["id"])] = {
            "options": gold["options"],
            "answer": gold["answer"],
            "category": (row.get("meta") or {})["category"],
        }
    return records


def score(predictions, records, *, allow_subset=False):
    details, unparsed = ([], 0)
    by_task: dict[str, list[float]] = {}
    for rid, record in records.items():
        response = (predictions.get(rid) or {}).get("response", "")
        letter, method = mcq.parse(response, record["options"])
        hit = letter == record["answer"]
        unparsed += mcq.unanswered(letter, method)
        details.append(
            {
                "id": rid,
                "score": float(hit),
                "category": record["category"],
                "predicted": letter,
                "method": method,
            }
        )
        by_task.setdefault(record["category"], []).append(float(hit))
    tasks = {
        name: {"count": len(v), "accuracy": 100.0 * sum(v) / len(v)}
        for name, v in sorted(by_task.items())
    }
    if not allow_subset and len(tasks) != SUBTASKS:
        raise SystemExit(
            f"BLINK: expected {SUBTASKS} sub-tasks, found {len(tasks)}. Overall is their mean, so a missing sub-task silently changes the metric."
        )
    micro = 100.0 * sum((r["score"] for r in details)) / len(details) if details else 0.0
    return (
        {
            "macro_accuracy": sum((t["accuracy"] for t in tasks.values())) / len(tasks),
            "micro_accuracy": micro,
            "count": len(records),
            "unparsed": unparsed,
            "by_task": tasks,
        },
        details,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--data", default="evaluation/data/blink")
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
    metrics, details = score(predictions, records, allow_subset=args.allow_subset)
    out = Path(args.out or Path(args.predictions).parent / "scores")
    metrics["evaluation_scope"] = "subset" if args.allow_subset else "full"
    metrics["benchmark_size"] = COUNT
    write_metrics(out, metrics, details)
    print(json.dumps({k: v for k, v in metrics.items() if not isinstance(v, dict)}, indent=1))
    print(f"-> {out}/metrics.json")


if __name__ == "__main__":
    main()
