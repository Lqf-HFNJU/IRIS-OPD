"""Multiple-choice accuracy.

Run with --predictions predictions.jsonl --data /path/to/benchmark --out scores.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluation import mcq
from evaluation.io import load_predictions, read_jsonl, records_path, write_metrics

COUNT = 4329


def load_records(data_dir):
    records = {}
    for row in read_jsonl(records_path(data_dir)):
        gold = row["gold"]
        meta = row.get("meta") or {}
        records[str(row["id"])] = {
            "options": gold["options"],
            "answer": gold["answer"],
            "group_id": str(meta["group"]),
        }
    return records


def score(predictions, records):
    groups: dict[str, list] = {}
    for rid, record in records.items():
        groups.setdefault(record["group_id"], []).append((rid, record))
    details, correct, unparsed, vanilla = ([], 0, 0, 0)
    for group_id, members in sorted(groups.items()):
        hits = []
        for rid, record in members:
            response = (predictions.get(rid) or {}).get("response", "")
            letter, method = mcq.parse(response, record["options"])
            unparsed += mcq.unanswered(letter, method)
            hit = letter == record["answer"]
            vanilla += hit
            hits.append(hit)
        ok = all(hits)
        correct += ok
        details.append(
            {"id": group_id, "score": float(ok), "rotations": len(members), "hits": sum(hits)}
        )
    return (
        {
            "circular_accuracy": 100.0 * correct / len(groups) if groups else 0.0,
            "vanilla_accuracy": 100.0 * vanilla / len(records) if records else 0.0,
            "groups": len(groups),
            "count": len(records),
            "unparsed": unparsed,
        },
        details,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--data", default="evaluation/data/mmbench")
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
    print(json.dumps(metrics, indent=1))
    print(f"-> {out}/metrics.json")


if __name__ == "__main__":
    main()
