# Reference: https://github.com/ByteDance-Seed/Bagel/tree/main/eval/gen/kris
# Thanks to the BAGEL and KRIS-Bench authors for their contributions.
# Copyright (c) 2025 mercurystraw
# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate kris edited images and write results and aggregate metrics."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evaluation.io import load_results, read_jsonl, write_jsonl, records_path, resolve_asset, write_metrics
from evaluation.judge import ask, make_client
from evaluation.editing.kris import judge as judging, metrics


def evaluate_record(record, client, data, images, judge_model):
    def read(relative):
        return resolve_asset(data, relative).read_bytes()

    meta = record.get("meta") or {}
    category = meta.get("type")
    if category is None:
        raise SystemExit(
            f"{record['id']}: no meta.type, so its judge prompt cannot be chosen. Run data preparation as described in evaluation/README.md."
        )
    edit_path = images / record["outputs"][0]
    if not edit_path.is_file():
        raise SystemExit(f"missing edited image: {edit_path}")
    edit_bytes = edit_path.read_bytes()
    sources = [read(p) for p in record.get("sources") or [record["source"]]]
    ground_truth = (meta.get("judge_images") or {}).get("gt")
    gt_bytes = read(ground_truth) if ground_truth else None
    base = {"id": record["id"], "category": category}
    scores, retries = ({}, 0)
    try:
        for metric, content, parser in judging.calls(record, edit_bytes, sources, gt_bytes):
            body = judging.payload(judge_model, content)
            values, used = ask(
                client, f"kris:{record['id']}:{metric}", body, judging.checked(metric, parser)
            )
            scores.update(values)
            retries += used
    except ValueError as error:
        return dict(base, status="unusable", reason=str(error), scores=scores)
    expected = set(metrics.expected_metrics(category))
    if set(scores) != expected:
        return dict(
            base,
            status="unusable",
            scores=scores,
            reason=f"expected {sorted(expected)}, got {sorted(scores)}",
        )
    return dict(base, status="ok", scores=scores, retries=retries)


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
        category = meta.get("type")
        metrics.expected_metrics(category)
        if not isinstance(meta.get("item"), dict):
            raise ValueError(f"{identifier}: meta.item is required")
        sources = record.get("sources") or [record["source"]]
        if not isinstance(sources, list) or not sources:
            raise ValueError(f"{identifier}: sources must be a nonempty list")
        for source in sources:
            resolve_asset(data, source)
        if category == "viewpoint_change":
            reference = (meta.get("judge_images") or {}).get("gt")
            if not reference:
                raise ValueError(f"{identifier}: viewpoint_change requires meta.judge_images.gt")
            resolve_asset(data, reference)
        if category == "temporal_prediction":
            names = meta.get("ori_names")
            if not isinstance(names, list) or len(names) != len(sources):
                raise ValueError(f"{identifier}: ori_names must match the source frames")
            numbers, _ = judging.temporal_frames(names)
            if len(numbers) != len(sources) or len(set(numbers)) != len(numbers):
                raise ValueError(f"{identifier}: source frames need distinct frame numbers")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", default="evaluation/data/kris", help="Benchmark directory or records.jsonl"
    )
    parser.add_argument("--images", type=Path, help="Directory containing the edited images")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--judge-model", default="gpt-4o")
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
