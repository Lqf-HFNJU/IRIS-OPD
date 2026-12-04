"""Accuracy for one Standard-CoT or Vision-CoT setting.

Run with --predictions predictions.jsonl --data /path/to/benchmark --out scores.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from evaluation import mcq
from evaluation.io import load_predictions, read_jsonl, records_path, write_metrics

from .metrics import get_multi_choice_info, parse_multi_choice_response

COUNT = 1730


def answer_region(response: str):
    if "</think>" in response:
        return (response.rsplit("</think>", 1)[-1].strip(), "after_think")
    return (response, "full")


def load_records(data_dir):
    records = {}
    for row in read_jsonl(records_path(data_dir)):
        gold = row["gold"]
        records[str(row["id"])] = {
            "options": gold["options"],
            "answer": gold["answer"],
            "category": (row.get("meta") or {}).get("category", "all"),
        }
    return records


def score(predictions, records):
    details, groups = ([], defaultdict(list))
    for rid, record in records.items():
        options = record["options"]
        ordered = [options[key] for key in sorted(options)]
        index, choices = get_multi_choice_info(ordered)
        text, region = answer_region((predictions.get(rid) or {}).get("response", ""))
        parsed, method = (mcq.boxed_answer(text, set(choices)), "boxed_final_answer")
        if parsed is None:
            parsed, method = (parse_multi_choice_response(text, choices, index), "official_parser")
            if parsed is None:
                letter, how = mcq.parse(text, {c: index[c] for c in choices})
                parsed, method = (
                    (letter, "rescue_" + how) if letter in choices else (None, "no_candidate")
                )
        row = {
            "id": rid,
            "parsed": parsed,
            "method": f"{region}:{method}",
            "score": float(parsed == record["answer"]),
        }
        details.append(row)
        groups[str(record["category"])].append(row["score"])
    return (
        {
            "accuracy": (
                100.0 * sum((r["score"] for r in details)) / len(details) if details else 0.0
            ),
            "count": len(details),
            "no_candidate": sum((r["method"].endswith("no_candidate") for r in details)),
            "boxed_final_answer": sum(("boxed_final_answer" in r["method"] for r in details)),
            "rescued": sum(("rescue_" in r["method"] for r in details)),
            "by_category": {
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
    parser.add_argument(
        "--data",
        required=True,
        help="evaluation/data/mmmu_pro (Standard) or evaluation/data/mmmu_pro_vision",
    )
    parser.add_argument("--out")
    parser.add_argument("--allow-subset", action="store_true",
                        help="Score only the supplied records and label the result as a subset")
    args = parser.parse_args()
    records = load_records(args.data)
    if not records:
        parser.error("The data file contains no records")
    if not args.allow_subset and len(records) != COUNT:
        raise SystemExit(f"Expected {COUNT} records for one MMMU-Pro setting, got {len(records)}")
    predictions = load_predictions(args.predictions, expected=len(records) if args.allow_subset else COUNT)
    if set(predictions) != set(records):
        raise ValueError("Prediction IDs must exactly match the benchmark records")
    metrics, details = score(predictions, records)
    benchmark_names = {row.get("benchmark") for row in read_jsonl(records_path(args.data))}
    settings = {"mmmupro-standard10-cot": "standard", "mmmupro-vision-cot": "vision"}
    if len(benchmark_names) != 1 or next(iter(benchmark_names)) not in settings:
        raise SystemExit(f"Expected exactly one supported MMMU-Pro setting, got {benchmark_names}")
    metrics["setting"] = settings[next(iter(benchmark_names))]
    out = Path(args.out or Path(args.predictions).parent / "scores")
    metrics["evaluation_scope"] = "subset" if args.allow_subset else "full"
    metrics["benchmark_size"] = COUNT
    write_metrics(out, metrics, details)
    print(json.dumps({k: v for k, v in metrics.items() if not isinstance(v, dict)}, indent=1))
    print(f"-> {out}/metrics.json")


if __name__ == "__main__":
    main()
