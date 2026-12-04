"""Prepare the English VisuLogic questions and extracted image archive."""

import json
from pathlib import Path
from evaluation.understanding._prepare import arguments, image_messages, reference, write_records

COT = ("Solve the complex visual logical reasoning problem through step-by-step reasoning. "
       "Think about the reasoning process first and answer the question following this format: "
       "Answer: \\boxed{$LETTER}.")


def records(args):
    with args.source.open() as stream:
        for line in stream:
            row = json.loads(line)
            images = [reference(args.images / row["image_path"], args.out)]
            yield {"id": row["id"], "benchmark": "visulogic", "images": images,
                   "messages": image_messages(images, row["question"] + COT),
                   "gold": {"answer": row["label"], "options": {key: key for key in "ABCD"}},
                   "meta": {"category": row["tag"], "question": row["question"]}}


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--images", type=Path, required=True, help="Directory containing the extracted images/ folder")
    args = parser.parse_args()
    write_records(args, records(args))
