"""Evaluate GenEval 2 with a local Qwen3-VL judge."""

import argparse
import json
from pathlib import Path
from evaluation.io import load_results, read_jsonl, records_path, write_jsonl, write_metrics
from .metrics import score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", help="JSONL records with id, prompt and one output image")
    parser.add_argument("--images", type=Path)
    parser.add_argument("--model-path", help="Qwen3-VL-8B-Instruct checkpoint")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument(
        "--questions", type=Path,
        help="Downloaded official geneval2_data.jsonl"
    )
    parser.add_argument("--results", type=Path, help="Previously computed results.jsonl")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--expect", type=int, default=800, help="Expected prompts; 0 permits a subset"
    )
    args = parser.parse_args()
    if args.results:
        rows = load_results(args.results)
    else:
        if not args.data or not args.images or not args.model_path or not args.questions:
            parser.error("--data, --images, --model-path and --questions are required")
        from .judge import Judge

        benchmark = list(read_jsonl(args.questions))
        questions = {r["prompt"]: r["vqa_list"] for r in benchmark}
        if len(questions) != len(benchmark):
            raise ValueError("The benchmark contains duplicate prompt texts")
        records = list(read_jsonl(records_path(args.data)))
        if not records or (args.expect and len(records) != args.expect):
            raise ValueError(f"Expected {args.expect or 'nonempty'} prompts, found {len(records)}")
        if len({str(r["id"]) for r in records}) != len(records):
            raise ValueError("Duplicate record IDs")
        if len({r["prompt"] for r in records}) != len(records):
            raise ValueError("GenEval 2 requires one record per prompt")
        for record in records:
            if record["prompt"] not in questions:
                raise ValueError(f"{record['id']}: prompt is absent from benchmark metadata")
            if len(record["outputs"]) != 1:
                raise ValueError(f"{record['id']}: expected one generated image")
            image = args.images / record["outputs"][0]
            if not image.is_file():
                raise FileNotFoundError(image)
        judge = Judge(args.model_path, args.device_map)
        rows = []
        for record in records:
            image = args.images / record["outputs"][0]
            atoms = judge(image, questions[record["prompt"]])
            rows.append({"id": record["id"], "atoms": atoms})
        write_jsonl(args.out / "results.jsonl", rows)
    if not rows or (args.expect and len(rows) != args.expect):
        raise ValueError(f"Expected {args.expect or 'nonempty'} prompts, found {len(rows)}")
    metrics, details = score([r["atoms"] for r in rows], [r["id"] for r in rows])
    write_metrics(args.out, metrics, details)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
