# Evaluation protocol and prompt reference: https://github.com/yuweihao/MM-Vet/blob/main/v2/mm-vet-v2_evaluator.py
# Thanks to the MM-Vet authors for their contributions.
"""MM-Vet v2 judge correctness score.

Run with --predictions predictions.jsonl --data /path/to/benchmark --out scores.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evaluation.io import load_predictions, read_jsonl, records_path, write_metrics
from evaluation.judge import make_client
from evaluation.understanding.mmvet.scoring import V2_RETRY_SUFFIX, grade

COUNT = 517
RUNS = 5
PROMPT = (Path(__file__).parent / "prompt.txt").read_text()
IMAGE_SUFFIXES = (".jpg", "jpeg", ".png")


def build_content(question: str, answer: str, prediction: str) -> str:
    query = ""
    for part in question.split("<IMG>"):
        query += "<image>" if part.endswith(IMAGE_SUFFIXES) else part
    return (
        PROMPT
        + "| "
        + " | ".join(
            [
                query.replace("\n", "<br>"),
                answer.replace("<AND>", " <AND> ").replace("<OR>", " <OR> ").replace("\n", "<br>"),
                prediction.replace("\n", "<br>"),
                "",
            ]
        )
    )


def load_records(data_dir):
    records = {}
    for row in read_jsonl(records_path(data_dir)):
        meta = row.get("meta") or {}
        records[str(row["id"])] = {
            "answer": row["gold"]["answer"],
            "question": meta["question"],
            "capabilities": meta["capabilities"],
        }
    return records


def score(predictions, records, client, model="gpt-4o", runs=RUNS, workers=16):
    items = [(rid, run) for rid in records for run in range(runs)]

    def one(item):
        rid, run = item
        record = records[rid]
        content = build_content(
            record["question"], record["answer"], (predictions.get(rid) or {}).get("response", "")
        )
        trace = []
        value, method = grade(client, content, model, V2_RETRY_SUFFIX, trace=trace)
        return rid, run, value, method, trace

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(one, items))
    scores = defaultdict(dict)
    traces = defaultdict(dict)
    for rid, run, value, method, trace in results:
        scores[rid][run] = value
        traces[rid][run] = {"method": method, "responses": trace}
    per_run = [100.0 * sum((scores[rid][i] for rid in records)) / len(records) for i in range(runs)]
    mean = sum(per_run) / runs
    capabilities, integrations = (defaultdict(list), defaultdict(list))
    for rid, record in records.items():
        value = sum(scores[rid].values()) / runs
        caps = sorted(set(record["capabilities"]))
        for cap in caps:
            capabilities[cap].append(value)
        integrations["_".join(caps)].append(value)
    details = [
        {
            "id": rid,
            "scores": [scores[rid][i] for i in range(runs)],
            "score": sum(scores[rid].values()) / runs,
            "judge_runs": [traces[rid][i] for i in range(runs)],
        }
        for rid in records
    ]
    kinds = defaultdict(int)
    for row in results:
        kinds[row[3]] += 1
    metrics = {
        "total": mean,
        "std": (sum(((v - mean) ** 2 for v in per_run)) / runs) ** 0.5,
        "per_run": per_run,
        "runs": runs,
        "judge_model": model,
        "count": len(records),
        "capabilities": {k: 100.0 * sum(v) / len(v) for k, v in sorted(capabilities.items())},
        "capability_integrations": {
            k: {"count": len(v), "score": 100.0 * sum(v) / len(v)}
            for k, v in sorted(integrations.items())
        },
        "judge_paths": dict(sorted(kinds.items())),
    }
    return (metrics, details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--data", required=True, help="Benchmark JSONL file or directory")
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default="gpt-4o")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--api-key")
    parser.add_argument("--api-base")
    parser.add_argument("--allow-subset", action="store_true",
                        help="Score only the supplied records and label the result as a subset")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    records = load_records(args.data)
    if not records:
        parser.error("The data file contains no records")
    predictions = load_predictions(args.predictions, expected=len(records) if args.allow_subset else COUNT)
    if set(predictions) != set(records):
        raise ValueError("Prediction IDs must exactly match the benchmark records")
    with make_client(api_key=args.api_key, base_url=args.api_base) as client:
        metrics, details = score(
            predictions, records, client, model=args.model, workers=args.workers
        )
    metrics["evaluation_scope"] = "subset" if args.allow_subset else "full"
    metrics["benchmark_size"] = COUNT
    write_metrics(args.out, metrics, details)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
