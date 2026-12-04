"""MATH-Vision answer extraction and equivalence.

Run with --predictions predictions.jsonl --data /path/to/benchmark --out scores.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from evaluation import mcq
from evaluation.io import load_predictions, read_jsonl, records_path, write_metrics

COUNT = 3040
ANSWER_PREFIX = re.compile("answer\\s*[:：]\\s*([^\\n]+)\\s*", re.I)
CUE = re.compile("(?im)\\b(?:final\\s+answer|answer)\\s*[:：]\\s*(\\S.*)$")
STRONG = (
    "whole_response_letter",
    "whole_response_explicit_answer",
    "unique_explicit_answer_phrase",
    "explicit_concluding_answer",
    "unique_explicit_marker",
)


def answer_region(response: str) -> str:
    return response.rsplit("</think>", 1)[-1].strip() if "</think>" in response else response


def strip_answer_prefix(response: str):
    match = ANSWER_PREFIX.fullmatch(response.strip())
    if match:
        return (match.group(1), "whole_response_answer_prefix")
    return (response, "official")


def answer_text(response: str, options):
    text = answer_region(response)
    if "oxed{" in text:
        return (response, "official_boxed")
    lines = [line.strip() for line in text.strip().split("\n") if line.strip()]
    if not lines:
        return (response, "official_empty")
    cues = list(CUE.finditer(text))
    segment = cues[-1].group(1).strip() if cues else lines[-1]
    if options:
        letters = {chr(65 + i): str(o) for i, o in enumerate(options)}
        letter, method = mcq.parse(segment, letters)
        if letter != mcq.NO_ANSWER and method in STRONG:
            return (letter, "v2_mcq_" + method)
        return (response, "official")
    if cues:
        return (segment, "v2_final_answer_cue")
    return (response, "official")


def load_records(data_dir):
    records = {}
    for row in read_jsonl(records_path(data_dir)):
        gold = row["gold"]
        records[str(row["id"])] = {
            "answer": str(gold["answer"]),
            "options": gold.get("options") or [],
            "subject": ((row.get("meta") or {}).get("subject") or (row.get("meta") or {}).get("category")
                        or gold.get("category")),
            "level": (row.get("meta") or {}).get("level", gold.get("level")),
        }
    return records


def score(predictions, records):
    from .metrics import evaluate_answer

    details, correct = ([], 0)
    by_subject = defaultdict(list)
    for rid, record in records.items():
        raw_response = (predictions.get(rid) or {}).get("response", "")
        region, region_method = answer_text(raw_response, record["options"])
        transformed, prefix_method = strip_answer_prefix(region)
        method = f"{region_method}:{prefix_method}"
        raw = {"answer": record["answer"], "options": record["options"]}
        parsed, correct_answer = evaluate_answer(transformed, raw["answer"], raw["options"])
        hit = float(correct_answer)
        correct += hit
        details.append({"id": rid, "score": hit, "parsed": parsed, "method": method})
        if record["subject"]:
            by_subject[record["subject"]].append(hit)
    total = len(records)
    return (
        {
            "accuracy": 100.0 * correct / total if total else 0.0,
            "count": total,
            "v2_rule_used": sum((1 for r in details if r["method"].startswith("v2_"))),
            "by_subject": {k: 100.0 * sum(v) / len(v) for k, v in sorted(by_subject.items())},
        },
        details,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--data", default="evaluation/data/mathvision")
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
