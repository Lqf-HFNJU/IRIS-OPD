"""Multiple-choice and open-answer accuracy.

Run with --predictions predictions.jsonl --data /path/to/benchmark --out scores.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from evaluation import mcq
from evaluation.io import load_predictions, read_jsonl, records_path, write_metrics

from . import metrics

COUNT = 900


def answer_region(response: str):
    if "</think>" in response:
        return (response.rsplit("</think>", 1)[-1].strip(), "after_think")
    return (response, "full")


def _stable(parsed):
    return sorted(parsed, key=str) if isinstance(parsed, list) else parsed


def load_records(data_dir):
    records = {}
    for row in read_jsonl(records_path(data_dir)):
        gold = row["gold"]
        records[str(row["id"])] = {
            "question_type": gold["question_type"],
            "answer": gold["answer"],
            "options": gold.get("options") or {},
            "subject": (row.get("meta") or {}).get("subject", "unknown"),
        }
    return records


def score(predictions, records):

    details, groups = ([], defaultdict(list))
    for rid, record in records.items():
        response = (predictions.get(rid) or {}).get("response", "")
        text, region = answer_region(response)
        if record["question_type"] == "multiple-choice":
            options = record["options"]
            parsed, method = mcq.parse(text, options)
            if mcq.unanswered(parsed, method):
                parsed = (
                    metrics.parse_multi_choice_response(text, list(options), options)
                    if text
                    else mcq.NO_ANSWER
                )
                method += "+author_parse_multi_choice"
            correct = metrics.eval_multi_choice(record["answer"], parsed)
        else:
            parsed, method = (_stable(metrics.parse_open_response(text)), "author_parse_open")
            correct = metrics.eval_open(record["answer"], parsed)
        row = {
            "id": rid,
            "parsed": parsed,
            "method": f"{region}:{method}",
            "question_type": record["question_type"],
            "score": float(bool(correct)),
        }
        details.append(row)
        groups[record["question_type"]].append(row["score"])
        groups["subject/" + record["subject"]].append(row["score"])
    scores = [row["score"] for row in details]
    return (
        {
            "accuracy": 100.0 * sum(scores) / len(scores) if scores else 0.0,
            "count": len(scores),
            "author_fallback_used": sum(
                ("author_parse_multi_choice" in r["method"] for r in details)
            ),
            "by_group": {
                k: {"count": len(v), "accuracy": 100.0 * sum(v) / len(v)}
                for k, v in sorted(groups.items())
            },
        },
        details,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--data", default="evaluation/data/mmmu")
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
