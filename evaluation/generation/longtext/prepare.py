"""Convert one language of official LongText-Bench prompts into inference records."""

import argparse
from evaluation.io import read_jsonl, write_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="text_prompts.jsonl or text_prompts_zh.jsonl")
    parser.add_argument("--out", required=True, help="Output location for prepared data")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    records, identifiers = [], set()
    for index, row in enumerate(read_jsonl(args.source)):
        identifier = str(row["prompt_id"])
        if identifier in identifiers or not row.get("prompt") or not row.get("text"):
            raise ValueError(f"Invalid or duplicate LongText prompt: {identifier}")
        identifiers.add(identifier)
        records.append({"id": identifier, "prompt": row["prompt"],
                        "outputs": [f"{identifier}_{sample}.png" for sample in range(4)],
                        "seeds": [args.seed + index * 4 + sample for sample in range(4)],
                        "meta": {"category": row.get("category", ""), "prompt_id": row["prompt_id"]}})
    if not records:
        raise ValueError("Empty LongText metadata")
    write_jsonl(args.out, records)
    print(f"{len(records)} records written to {args.out}")


if __name__ == "__main__":
    main()
