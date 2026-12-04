"""Prepare the image-question split of SEED-Bench from its public TSV."""

from evaluation.understanding._prepare import arguments, image_messages, options, read_tsv, tsv_images, write_records


def records(args):
    for index, row in enumerate(read_tsv(args.source)):
        choices = options(row)
        text = row["question"] + "\n" + "".join(f"{key}. {value}\n" for key, value in choices.items())
        text += "Answer with the option's letter from the given choices directly."
        images = tsv_images(row, args.out, index, jpeg=True)
        yield {"id": row["index"], "benchmark": "seedbench-img", "images": images,
               "messages": image_messages(images, text), "gold": {"answer": row["answer"], "options": choices},
               "meta": {"category": row["category"], "question": row["question"]}}


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    write_records(args, records(args))
