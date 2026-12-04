"""Prepare MMMU validation with the BAGEL CoT prompt and first-image resize."""

import io
import json
from pathlib import Path
from PIL import Image
from evaluation.understanding._prepare import arguments, image_messages, listed, parquet_rows, save_image, write_records

PREFIX = ("You should first think about the reasoning process in the mind and then provide the user with the answer. "
          "The reasoning process is enclosed within <think> </think> tags, i.e. <think> reasoning process here </think> answer here.")


def records(args):
    answers = json.loads(args.answers.read_text())
    for index, row in enumerate(parquet_rows(args.source, "*/validation-*.parquet")):
        images = []
        for slot in range(1, 8):
            value = row.get(f"image_{slot}")
            if value is None:
                continue
            picture = Image.open(io.BytesIO(value["bytes"]))
            if slot == 1:
                picture = picture.resize((picture.width * 2, picture.height * 2), Image.Resampling.BILINEAR)
            if picture.mode == "RGBA" or picture.info.get("transparency") is not None:
                picture = picture.convert("RGBA")
                background = Image.new("RGB", picture.size, "white")
                background.paste(picture, mask=picture.getchannel("A"))
                picture = background
            else:
                picture = picture.convert("RGB")
            images.append(save_image(picture, args.out, f"{index:06d}_{slot:02d}"))
        choices = {chr(65+i): str(value).strip() for i, value in enumerate(listed(row["options"]))}
        question = row["question"].strip()
        if choices:
            text = PREFIX + "Question: " + question + " Options: "
            text += "\n".join(f"{key}. {value}" for key, value in choices.items())
            text += " \nAnswer with the option's letter from the given choices directly."
        else:
            text = PREFIX + question + "\nAnswer the question using a single word or phrase."
        gold = answers[row["id"]]
        yield {"id": row["id"], "benchmark": "mmmu-val", "images": images,
               "messages": image_messages(images, text),
               "gold": {"answer": gold["ground_truth"], "question_type": gold["question_type"], "options": choices},
               "meta": {"subject": "_".join(row["id"].split("_")[1:-1])}}


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--answers", type=Path, required=True, help="BAGEL answer_dict_val.json")
    args = parser.parse_args()
    write_records(args, records(args))
