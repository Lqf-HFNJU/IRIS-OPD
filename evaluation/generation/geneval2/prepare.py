"""Convert official GenEval 2 prompts into inference records."""

import argparse
from evaluation.io import read_jsonl, write_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Official geneval2_data.jsonl")
    parser.add_argument("--out", default="evaluation/data/geneval2/records.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rows, prompts = [], set()
    for index, metadata in enumerate(read_jsonl(args.source)):
        prompt = metadata["prompt"]
        if not prompt or not metadata.get("vqa_list") or prompt in prompts:
            raise ValueError(f"Invalid or duplicate GenEval 2 prompt at row {index + 1}")
        prompts.add(prompt)
        identifier = f"{index:04d}"
        rows.append({"id": identifier, "prompt": prompt, "outputs": [f"{identifier}.png"],
                     "seeds": [args.seed + index], "meta": {}})
    if not rows:
        raise ValueError("Empty GenEval 2 metadata")
    write_jsonl(args.out, rows)
    print(f"{len(rows)} records written to {args.out}")


if __name__ == "__main__":
    main()
