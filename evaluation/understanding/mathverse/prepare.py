"""Prepare the MathVerse image split using its TSV and original evaluator questions."""

import json
from pathlib import Path
from evaluation.understanding._prepare import arguments, image_messages, read_tsv, tsv_images, write_records


def records(args):
    annotations = {str(row["sample_index"]): row for row in json.loads(args.annotations.read_text())}
    for index, row in enumerate(read_tsv(args.source)):
        original = annotations[str(row["sample_index"])]
        if str(original["answer"]) != row["answer"]:
            raise ValueError(f"{row['index']}: TSV and original JSON answers disagree")
        images = tsv_images(row, args.out, index, jpeg=True)
        yield {"id": row["index"], "benchmark": "mathverse", "images": images,
               "messages": image_messages(images, row["question"]),
               "gold": {"answer": row["answer"], "question_for_eval": original["question"],
                        "question_type": original["question_type"], "problem_version": original["problem_version"]},
               "meta": {"question": row["question"]}}


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--annotations", type=Path, required=True, help="Official MathVerse testmini.json")
    args = parser.parse_args()
    write_records(args, records(args))
