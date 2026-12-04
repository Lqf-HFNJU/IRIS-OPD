"""Prepare the ten-option Standard-CoT or Vision-CoT MMMU-Pro TSV."""

import re
from evaluation.understanding._prepare import arguments, image_messages, listed, options, read_tsv, tsv_images, write_records

STANDARD = ("Answer the following multiple-choice question. The last line of your response should be of the following format: "
            "'Answer: $LETTER' (without quotes) where LETTER is one of the options. Think step by step before answering. ")
VISION = ("Answer the following multiple-choice question in the image. The last line of your response should be of the following format: "
          "'Answer: $LETTER' (without quotes) where LETTER is one of the options. Think step by step before answering. ")


def records(args):
    for index, row in enumerate(read_tsv(args.source)):
        # Standard multi-image payloads are already encoded benchmark images.
        # Preserve their bytes instead of applying another lossy JPEG encoding.
        preserve_encoded = args.setting == "standard" and len(listed(row["image"])) > 1
        images = tsv_images(row, args.out, index, jpeg=not preserve_encoded)
        choices = options(row)
        if args.setting == "vision":
            messages = image_messages(images, VISION)
        else:
            text = "Question: " + row["question"] + "\nOptions:\n"
            text += "".join(f"{key}. {value}\n" for key, value in choices.items()) + STANDARD
            messages = []
            for piece in re.split(r"(<image \d+>)", text):
                match = re.fullmatch(r"<image (\d+)>", piece)
                if match:
                    ref = int(match.group(1)) - 1
                    if not 0 <= ref < len(images):
                        raise ValueError(f"{row['index']}: missing image {ref+1}")
                    messages.append({"type": "image", "ref": ref})
                elif piece:
                    messages.append({"type": "text", "text": piece})
        yield {"id": row["index"], "benchmark": "mmmupro-vision-cot" if args.setting == "vision" else "mmmupro-standard10-cot",
               "images": images, "messages": messages, "gold": {"answer": row["answer"], "options": choices},
               "meta": {"category": row["category"]}}


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--setting", choices=["standard", "vision"], required=True)
    args = parser.parse_args()
    write_records(args, records(args))
