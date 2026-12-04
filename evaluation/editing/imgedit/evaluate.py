# Reference: https://github.com/ByteDance-Seed/Bagel/blob/main/eval/gen/imgedit/basic_bench.py
# Thanks to the BAGEL and ImgEdit authors for their contributions.
# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate imgedit edited images and write results and aggregate metrics."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evaluation.io import load_results, read_jsonl, write_jsonl, records_path, resolve_asset, write_metrics
from evaluation.judge import ask, make_client
from evaluation.editing.imgedit import judge as judging, metrics


def evaluate_record(record, client, data, images, judge_model, prompts=None):
    meta = record.get("meta") or {}
    edit_type = meta.get("edit_type") or meta.get("task_type")
    if edit_type not in prompts:
        raise SystemExit(
            f"{record['id']}: edit type {edit_type!r} has no rubric; the record and the judging rubrics disagree."
        )
    source_path = resolve_asset(data, record["source"])
    edit_path = images / record["outputs"][0]
    for path in (source_path, edit_path):
        if not path.is_file():
            raise SystemExit(f"missing image: {path}")
    body = judging.payload(
        judge_model, prompts[edit_type], record["prompt"], source_path, edit_path
    )

    def parse(text):
        return judging.parse_scores(text, prompts[edit_type])

    try:
        verdict, retries = ask(client, f"imgedit:{record['id']}", body, parse)
    except ValueError as error:
        return {
            "id": record["id"],
            "status": "unusable",
            "reason": str(error),
            "edit_type": edit_type,
        }
    return {
        "id": record["id"],
        "status": "ok",
        "score": verdict["score"],
        "components": verdict["components"],
        "edit_type": edit_type,
        "retries": retries,
    }


def validate_records(records, data, images, prompts):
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
        edit_type = meta.get("edit_type") or meta.get("task_type")
        if edit_type not in prompts:
            raise ValueError(f"{identifier}: unknown edit type {edit_type!r}")
        if not isinstance(record.get("prompt"), str) or not record["prompt"].strip():
            raise ValueError(f"{identifier}: a nonempty editing prompt is required")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", default="evaluation/data/imgedit", help="Benchmark directory or records.jsonl"
    )
    parser.add_argument("--images", type=Path, help="Directory containing the edited images")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--judge-model", default="gpt-4o")
    parser.add_argument("--api-key", help="Defaults to OPENAI_API_KEY")
    parser.add_argument("--api-base", help="Defaults to OPENAI_BASE_URL")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--results", type=Path, help="Aggregate existing results.jsonl without API calls"
    )
    parser.add_argument(
        "--prompts",
        type=Path,
        default=Path("evaluation/data/imgedit/raw/Benchmark/singleturn/judge_prompt.json"),
        help="Judging rubrics from the official Benchmark.tar archive",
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
        if not args.prompts.is_file():
            parser.error(
                "Missing judging rubrics: extract Benchmark.tar under evaluation/data/imgedit/raw or pass --prompts"
            )
        prompts = json.loads(args.prompts.read_text(encoding="utf-8"))
        validate_records(records, args.data, args.images, prompts)
        with make_client(args.api_key, args.api_base) as client:

            def one(record):
                return evaluate_record(
                    record, client, args.data, args.images, args.judge_model, prompts
                )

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
