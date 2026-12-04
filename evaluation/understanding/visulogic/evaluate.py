"""Visual-logic multiple-choice accuracy.

Run with --predictions predictions.jsonl --data /path/to/benchmark --out scores.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluation import mcq
from evaluation.io import load_predictions, read_jsonl, records_path, write_metrics

from .metrics import Option_list, extract_lang_content, extract_last_boxed_content

COUNT = 1000


def answer_region(response: str) -> str:
    return response.rsplit("</think>", 1)[-1].strip() if "</think>" in response else response


def parse(response: str):
    letters = Option_list
    text = answer_region(response)
    value = (extract_last_boxed_content(text) or "").strip()
    if value in letters:
        return (value, "official_box")
    value = extract_lang_content(text)
    if value in letters:
        return (value, "official_lang")
    letter, method = mcq.parse(response, {k: k for k in letters})
    return (letter, "uu_mcq_" + method)


def load_records(data_dir):
    records = {}
    for row in read_jsonl(records_path(data_dir)):
        records[str(row["id"])] = {"answer": row["gold"]["answer"]}
    return records


def score(predictions, records):
    details, correct = ([], 0)
    official_parsed = mcq_parsed = unparsed = 0
    for rid, record in records.items():
        response = (predictions.get(rid) or {}).get("response", "")
        letter, method = parse(response)
        hit = letter == record["answer"]
        correct += hit
        if method.startswith("official_"):
            official_parsed += 1
        elif letter != mcq.NO_ANSWER:
            mcq_parsed += 1
        else:
            unparsed += 1
        details.append({"id": rid, "score": float(hit), "predicted": letter, "method": method})
    total = len(records)
    return (
        {
            "accuracy": 100.0 * correct / total if total else 0.0,
            "count": total,
            "official_rules_parsed": official_parsed,
            "uu_mcq_parsed": mcq_parsed,
            "unparsed": unparsed,
        },
        details,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--data", default="evaluation/data/visulogic")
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
