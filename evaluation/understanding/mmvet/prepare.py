"""Prepare MM-Vet v1 with the BAGEL JPEG inputs and prompt."""

from evaluation.understanding._prepare import arguments, image_messages, read_tsv, tsv_images, write_records


def records(args):
    for index, row in enumerate(read_tsv(args.source)):
        images = tsv_images(row, args.out, index, jpeg=True, jpeg_quality=95)
        yield {"id": f"v1_{int(row['index']) - 1}", "benchmark": "mmvet", "images": images,
               "messages": image_messages(images, row["question"] + " "),
               "gold": {"answer": row["answer"]},
               "meta": {"question": row["question"], "capability": row["category"]}}


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    write_records(args, records(args))
