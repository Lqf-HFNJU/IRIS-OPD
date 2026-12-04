"""Prepare OCRBench v1 from its public TSV."""

from evaluation.understanding._prepare import arguments, image_messages, listed, read_tsv, tsv_images, write_records


def records(args):
    for index, row in enumerate(read_tsv(args.source)):
        images = tsv_images(row, args.out, index, jpeg=True)
        yield {"id": row["index"], "benchmark": "ocrbench", "images": images,
               "messages": image_messages(images, row["question"]),
               "gold": {"answers": [str(x) for x in listed(row["answer"])], "category": row["category"]},
               "meta": {"category": row["category"], "question": row["question"]}}


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    write_records(args, records(args))
