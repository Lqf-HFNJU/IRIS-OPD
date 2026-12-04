# Reference: https://github.com/ByteDance-Seed/Bagel/blob/main/eval/gen/gedit/test_gedit_score.py
# Thanks to the BAGEL authors for their contributions.
# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate gedit edited images and write results and aggregate metrics."""
import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evaluation.io import load_results, read_jsonl, write_jsonl, records_path, resolve_asset, write_metrics
from evaluation.judge import ask, make_client
from evaluation.editing.gedit import judge as judging, metrics


def evaluate_record(record, client, data, images, judge_model):
    from PIL import Image

    sc_prompt, pq_prompt = judging.SEMANTIC, judging.QUALITY
    source_path = resolve_asset(data, record["source"])
    edit_path = images / record["outputs"][0]
    for path in (source_path, edit_path):
        if not path.is_file():
            raise SystemExit(f"missing image: {path}")
    with Image.open(source_path) as handle:
        handle.load()
        source = handle.copy()
    with Image.open(edit_path) as handle:
        handle.load()
        edit = handle.convert("RGB")
    edit = edit.resize(source.size)
    group = (record.get("meta") or {}).get("task_type") or (record.get("meta") or {}).get("task")
    try:
        sc, sc_retries = ask(
            client,
            f"gedit:{record['id']}:SC",
            judging.payload(
                judge_model, sc_prompt.replace("<instruction>", record["prompt"]), [source, edit]
            ),
            judging.parse_scores,
        )
        pq, pq_retries = ask(
            client,
            f"gedit:{record['id']}:PQ",
            judging.payload(judge_model, pq_prompt, [edit]),
            judging.parse_scores,
        )
    except ValueError as error:
        return {"id": record["id"], "status": "unusable", "reason": str(error), "group": group}
    semantic, quality = (min(sc), min(pq))
    return {
        "id": record["id"],
        "status": "ok",
        "SC": semantic,
        "PQ": quality,
        "O": math.sqrt(semantic * quality),
        "sc_scores": sc,
        "pq_scores": pq,
        "retries": sc_retries + pq_retries,
        "group": group,
    }


def validate_records(records, data, images):
    """Check the complete input set before issuing judge requests."""
    seen = set()
    for record in records:
        identifier = record.get("id")
        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError("Each benchmark record needs a nonempty string id")
        if identifier in seen:
            raise ValueError(f"Duplicate record id: {identifier}")
        seen.add(identifier)
        outputs = record.get("outputs")
        if (
            not isinstance(outputs, list)
            or len(outputs) != 1
            or not isinstance(outputs[0], str)
            or not outputs[0]
        ):
            raise ValueError(f"{identifier}: exactly one edited output is required")
        if not (images / outputs[0]).is_file():
            raise FileNotFoundError(images / outputs[0])
        meta = record.get("meta") or {}
        resolve_asset(data, record["source"])
        group = meta.get("task_type") or meta.get("task")
        if not isinstance(group, str) or not group.strip():
            raise ValueError(f"{identifier}: meta.task_type or meta.task is required")
        if not isinstance(record.get("prompt"), str) or not record["prompt"].strip():
            raise ValueError(f"{identifier}: a nonempty editing prompt is required")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", default="evaluation/data/gedit", help="Benchmark directory or records.jsonl"
    )
    parser.add_argument("--images", type=Path, help="Directory containing the edited images")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--judge-model", default="gpt-4.1")
    parser.add_argument("--api-key", help="Defaults to OPENAI_API_KEY")
    parser.add_argument("--api-base", help="Defaults to OPENAI_BASE_URL")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--results", type=Path, help="Aggregate existing results.jsonl without API calls"
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.results:
        rows = load_results(args.results)
    else:
        if args.images is None:
            parser.error("--images is required unless --results is supplied")
        records = list(read_jsonl(records_path(args.data)))
        if not records:
            raise ValueError("The benchmark contains no records")
        validate_records(records, args.data, args.images)
        with make_client(args.api_key, args.api_base) as client:

            def one(record):
                return evaluate_record(record, client, args.data, args.images, args.judge_model)

            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                rows = list(pool.map(one, records))
        write_jsonl(args.out / "results.jsonl", rows)
    if not rows:
        raise ValueError("There are no judgments to aggregate")
    summary, per_sample = metrics.score(rows)
    write_metrics(args.out, summary, per_sample)
    print(
        json.dumps(
            {
                "overall": summary["overall"],
                "count": len(rows),
                "unusable": len(summary["unusable"]),
            },
            indent=2,
        )
    )
    print(args.out / "metrics.json")


if __name__ == "__main__":
    main()
