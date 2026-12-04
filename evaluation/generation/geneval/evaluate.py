"""Evaluate GenEval object counts, colors and spatial relationships."""

import argparse
import json
from pathlib import Path

from evaluation.io import load_results, read_jsonl, records_path, write_jsonl, write_metrics
from .metrics import score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", help="JSONL records with id, outputs and GenEval metadata")
    parser.add_argument("--images", type=Path)
    parser.add_argument("--model-path", type=Path, help="Mask2Former .pth checkpoint")
    parser.add_argument("--model-config", type=Path, help="MMDetection Mask2Former config")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--clip-cache")
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--counting-threshold", type=float, default=0.9)
    parser.add_argument("--max-objects", type=int, default=16)
    parser.add_argument("--max-overlap", type=float, default=1.0)
    parser.add_argument("--position-threshold", type=float, default=0.1)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--expect-images", type=int, default=2212, help="Expected images; 0 permits a subset"
    )
    args = parser.parse_args()
    if args.results:
        rows = load_results(args.results, key="filename")
    else:
        if not args.data or not args.images or not args.model_path or not args.model_config:
            parser.error("--data, --images, --model-path and --model-config are required")
        from .judge import Judge

        records = list(read_jsonl(records_path(args.data)))
        count = sum(len(record["outputs"]) for record in records)
        if not count or (args.expect_images and count != args.expect_images):
            raise ValueError(f"Expected {args.expect_images or 'nonempty'} images, found {count}")
        if len({str(r["id"]) for r in records}) != len(records):
            raise ValueError("Duplicate record IDs")
        for record in records:
            if not record["outputs"] or "tag" not in record["meta"]:
                raise ValueError(
                    f"{record['id']}: generated images and GenEval metadata are required"
                )
            for name in record["outputs"]:
                if not (args.images / name).is_file():
                    raise FileNotFoundError(args.images / name)
        checkpoint = args.model_path
        if checkpoint.is_dir():
            checkpoint /= "mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.pth"
        judge = Judge(
            checkpoint,
            args.model_config,
            args.device,
            args.clip_cache,
            threshold=args.threshold,
            counting_threshold=args.counting_threshold,
            max_objects=args.max_objects,
            max_overlap=args.max_overlap,
            position_threshold=args.position_threshold,
        )
        rows = []
        for record in records:
            metadata = {"prompt": record["prompt"], **record["meta"]}
            for name in record["outputs"]:
                image = args.images / name
                if not image.is_file():
                    raise FileNotFoundError(image)
                rows.append(judge(image, metadata))
        write_jsonl(args.out / "results.jsonl", rows)
    if not rows or (args.expect_images and len(rows) != args.expect_images):
        raise ValueError(f"Expected {args.expect_images or 'nonempty'} images, found {len(rows)}")
    metrics, details = score(rows)
    write_metrics(args.out, metrics, details)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
