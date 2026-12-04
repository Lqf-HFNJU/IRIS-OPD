"""Evaluate LongText-Bench with OCR and English word or Chinese character matching."""

import argparse
import json
from pathlib import Path
from evaluation.io import load_results, read_jsonl, records_path, write_jsonl, write_metrics
from .metrics import score, score_row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data")
    parser.add_argument("--images", type=Path)
    parser.add_argument("--model-path", help="Qwen2.5-VL-7B-Instruct checkpoint")
    parser.add_argument(
        "--mode",
        choices=["en", "zh"],
        help="Language; inferred from an -en/-zh data name if omitted",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--expect", type=int, default=640, help="Expected images; 0 permits a subset"
    )
    args = parser.parse_args()
    if args.results:
        rows = load_results(args.results, key="image")
    else:
        if not args.data or not args.images or not args.model_path or not args.prompts:
            parser.error("--data, --images, --model-path and --prompts are required")
        if args.mode is None:
            name = Path(args.data).stem if Path(args.data).is_file() else Path(args.data).name
            if not name.endswith(("-en", "-zh")):
                parser.error("Specify --mode en or --mode zh")
            args.mode = name[-2:]
        import torch
        from .judge import Judge

        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)
        prompts = {str(r["prompt_id"]): r for r in read_jsonl(args.prompts)}
        records = list(read_jsonl(records_path(args.data)))
        count = sum(len(record["outputs"]) for record in records)
        if not count or (args.expect and count != args.expect):
            raise ValueError(f"Expected {args.expect or 'nonempty'} images, found {count}")
        if len({str(r["id"]) for r in records}) != len(records):
            raise ValueError("Duplicate record IDs")
        for record in records:
            if str(record["id"]) not in prompts:
                raise ValueError(f"{record['id']}: prompt is absent from metadata")
            for name in record["outputs"]:
                if not (args.images / name).is_file():
                    raise FileNotFoundError(args.images / name)
        judge, rows = Judge(args.model_path, args.device), []
        # The checkpoint samples tokens; filename order preserves the benchmark's RNG stream.
        samples = sorted(
            ((name, record) for record in records for name in record["outputs"]),
            key=lambda item: item[0],
        )
        for name, record in samples:
            prompt = prompts[str(record["id"])]
            image = args.images / name
            if not image.is_file():
                raise FileNotFoundError(image)
            row = {
                "image": name,
                "prompt_id": record["id"],
                "prompt": prompt["prompt"],
                "category": prompt.get("category", ""),
                "length": prompt.get("length", ""),
                "text_length": prompt.get("text_length"),
                "ocr_gt": prompt["text"],
                "ocr_results": judge(image),
            }
            rows.append(score_row(row, args.mode))
        write_jsonl(args.out / "results.jsonl", rows)
    if not rows or (args.expect and len(rows) != args.expect):
        raise ValueError(f"Expected {args.expect or 'nonempty'} images, found {len(rows)}")
    metrics, details = score(rows)
    write_metrics(args.out, metrics, details)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
