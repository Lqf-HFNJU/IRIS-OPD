"""Evaluate four images per DPG-Bench prompt with mPLUG VQA."""

import argparse
import json
from pathlib import Path
from evaluation.io import read_jsonl, records_path, write_jsonl, write_metrics
from .metrics import score
from .questions import load_questions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data")
    parser.add_argument("--images", type=Path)
    parser.add_argument("--model-path", help="mPLUG visual-question-answering checkpoint")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--questions", type=Path, help="Downloaded official dpg_bench.csv")
    parser.add_argument("--results", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--expect", type=int, default=1065, help="Expected prompts; 0 permits a subset"
    )
    args = parser.parse_args()
    if args.results:
        rows = list(read_jsonl(args.results))
    else:
        if not args.data or not args.images or not args.model_path or not args.questions:
            parser.error("--data, --images, --model-path and --questions are required")
        from .judge import Judge, score_images

        questions = load_questions(args.questions)
        records = list(read_jsonl(records_path(args.data)))
        if not records or (args.expect and len(records) != args.expect):
            raise ValueError(f"Expected {args.expect or 'nonempty'} prompts, found {len(records)}")
        if len({str(r["id"]) for r in records}) != len(records):
            raise ValueError("Duplicate record IDs")
        for record in records:
            if str(record["id"]) not in questions:
                raise ValueError(f"{record['id']}: missing DPG questions")
            images = [args.images / name for name in record["outputs"]]
            if len(images) != 4:
                raise ValueError(f"{record['id']}: DPG requires four generated images")
            for image in images:
                if not image.is_file():
                    raise FileNotFoundError(image)
        judge, rows = Judge(args.model_path, args.device), []
        for record in records:
            images = [args.images / name for name in record["outputs"]]
            rows.append(
                {"id": record["id"], **score_images(images, questions[str(record["id"])], judge)}
            )
        write_jsonl(args.out / "results.jsonl", rows)
    if not rows or (args.expect and len(rows) != args.expect):
        raise ValueError(f"Expected {args.expect or 'nonempty'} prompts, found {len(rows)}")
    metrics, details = score(rows)
    write_metrics(args.out, metrics, details)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
