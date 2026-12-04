# Reference: https://github.com/ByteDance-Seed/Bagel/blob/main/eval/gen/rise/gpt_eval.py
# Thanks to the BAGEL and RISEBench authors for their contributions.
# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate rise edited images and write results and aggregate metrics."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evaluation.io import load_results, read_jsonl, write_jsonl, records_path, resolve_asset, write_metrics
from evaluation.judge import ask, make_client
from evaluation.editing.rise import judge as judging, metrics


def evaluate_record(record, client, data, images, judge_model):
    def read(relative):
        return resolve_asset(data, relative).read_bytes()

    meta = record.get("meta") or {}
    item = meta.get("item")
    if not item:
        raise SystemExit(
            f"{record['id']}: no meta.item, so its judge routing cannot be chosen. Run data preparation as described in evaluation/README.md."
        )
    edit_path = images / record["outputs"][0]
    if not edit_path.is_file():
        raise SystemExit(f"missing edited image: {edit_path}")
    edit_bytes = edit_path.read_bytes()
    first_key, prompts, needs_first = judging.rise_plan(item)
    if first_key == "image":
        first = read(record["source"])
    else:
        reference = (meta.get("judge_images") or {}).get("reference_img")
        if reference is None:
            raise SystemExit(f"{record['id']}: routed to reference_img but its path is missing")
        first = read(reference)
    shown = {
        "judge1": [first, edit_bytes],
        "judge2": [first, edit_bytes] if needs_first else [edit_bytes],
        "judge3": [edit_bytes],
    }
    base = {
        "id": record["id"],
        "category": item["category"],
        "subtask": item.get("subtask"),
        "consistency_free": item.get("consistency_free") == "True",
    }
    judged, retries = ({}, 0)
    try:
        for name in ("judge1", "judge2", "judge3"):
            if name not in prompts:
                continue
            body = judging.payload(judge_model, prompts[name], shown[name])
            value, used = ask(
                client, f"rise:{record['id']}:{name}", body, judging.rise_parser(item["category"])
            )
            judged[name] = value
            retries += used
    except ValueError as error:
        return dict(
            base, status="unusable", reason=str(error), judged=judged, complete=0, score=None
        )
    dims = metrics.rise_dimensions(item, judged)
    return dict(
        base,
        status="ok",
        judged=judged,
        dims=dims,
        score=metrics.rise_score(item, dims),
        complete=metrics.rise_complete(item, dims),
        retries=retries,
    )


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
        item = meta.get("item")
        if not isinstance(item, dict):
            raise ValueError(f"{identifier}: meta.item is required")
        first_key, _, _ = judging.rise_plan(item)
        if first_key == "reference_img":
            reference = (meta.get("judge_images") or {}).get("reference_img")
            if not reference:
                raise ValueError(f"{identifier}: meta.judge_images.reference_img is required")
            resolve_asset(data, reference)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", default="evaluation/data/rise", help="Benchmark directory or records.jsonl"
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
