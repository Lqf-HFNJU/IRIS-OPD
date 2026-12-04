"""Prepare MM-Vet v2 while preserving interleaved image references."""

import json
from evaluation.understanding._prepare import arguments, reference, write_records


def records(args):
    data = json.loads((args.source / "mm-vet-v2.json").read_text())
    for identifier, row in data.items():
        images, messages = [], []
        for part in row["question"].split("<IMG>"):
            part = part.strip()
            if part.endswith((".jpg", ".png", ".jpeg")):
                messages.append({"type": "image", "ref": len(images)})
                images.append(reference(args.source / "images" / part, args.out))
            elif part:
                messages.append({"type": "text", "text": part})
        if not images:
            raise ValueError(f"{identifier}: no image references")
        yield {"id": identifier, "benchmark": "mmvet-v2", "images": images, "messages": messages,
               "gold": {"answer": row["answer"]},
               "meta": {"question": row["question"], "capability": ",".join(row["capability"]),
                        "capabilities": row["capability"]}}


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    write_records(args, records(args))
