"""Prepare mmstar from its public VLMEvalKit TSV."""

from evaluation.understanding._prepare import arguments, image_messages, mcq_prompt, options, read_tsv, tsv_images, write_records


def records(args):
    for index, row in enumerate(read_tsv(args.source)):
        images = tsv_images(row, args.out, index, jpeg=True)
        yield {"id": row["index"], "benchmark": "mmstar", "images": images,
               "messages": image_messages(images, mcq_prompt(row)),
               "gold": {"answer": row["answer"], "options": options(row)},
               "meta": {"category": row["category"]}}


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    write_records(args, records(args))
