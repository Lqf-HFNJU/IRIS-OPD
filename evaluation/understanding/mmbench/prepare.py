"""Prepare MMBench DEV English V1 from the public TSV, including image references."""

from evaluation.understanding._prepare import arguments, image_messages, options, read_tsv, tsv_images, write_records


def records(args):
    rows = list(read_tsv(args.source))
    lookup = {row["index"]: row for row in rows}
    groups = list(dict.fromkeys(int(row["index"]) % 1000000 for row in rows))
    selected = set(groups[:args.groups]) if args.groups is not None else set(groups)
    for index, row in enumerate(rows):
        if int(row["index"]) % 1000000 not in selected:
            continue
        choices = options(row)
        text = (row["hint"] + "\n") if row.get("hint") not in (None, "", "nan") else ""
        text += row["question"] + "\n"
        text += "".join(f"{key}. {value}\n" for key, value in choices.items())
        text += "Answer with the option's letter from the given choices directly."
        images = tsv_images(row, args.out, index, lookup)
        yield {"id": row["index"], "benchmark": "mmbench-dev-en", "images": images,
               "messages": image_messages(images, text), "gold": {"answer": row["answer"], "options": choices},
               "meta": {"group": int(row["index"]) % 1000000, "category": row["category"]}}


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--groups", type=int, help="Prepare the first N complete circular groups")
    args = parser.parse_args()
    if args.limit is not None:
        parser.error("Use --groups instead of --limit to keep circular groups complete")
    if args.groups is not None and args.groups <= 0:
        parser.error("--groups must be positive")
    write_records(args, records(args))
