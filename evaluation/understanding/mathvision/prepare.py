"""Prepare the MATH-Vision TSV using the official corrected answer annotations."""

import json
from pathlib import Path
from evaluation.understanding._prepare import arguments, image_messages, read_tsv, tsv_images, write_records


def records(args):
    annotations = {str(row["id"]): row for row in map(json.loads, args.annotations.read_text().splitlines())}
    for index, row in enumerate(read_tsv(args.source)):
        answer = annotations[row["index"]]
        images = tsv_images(row, args.out, index, jpeg=True)
        yield {"id": row["index"], "benchmark": "math-vision", "images": images,
               "messages": image_messages(images, row["question"]),
               "gold": {"answer": str(answer["answer"]), "options": answer["options"],
                        "choices": row["choices"], "level": int(row["level"]), "category": row["category"]},
               "meta": {"subject": row["category"], "level": int(row["level"]), "question": row["question"]}}


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--annotations", type=Path, required=True, help="Official MATH-V data/test.jsonl")
    args = parser.parse_args()
    write_records(args, records(args))
