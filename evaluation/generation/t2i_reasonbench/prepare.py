"""Join the official T2I-ReasonBench prompts and evaluation criteria by ID."""

import argparse
import json
from pathlib import Path
from evaluation.io import write_jsonl
from .prompts import TURNS

PROMPT_FILES = {"idiom": "idiom_interpretation", "textual_image": "textual_image_design",
                "entity": "entity_reasoning", "scientific": "scientific_reasoning"}


def indexed(path):
    rows = json.loads(path.read_text(encoding="utf-8"))
    result = {int(row["id"]): row for row in rows}
    if not rows or len(result) != len(rows):
        raise ValueError(f"Empty or duplicate IDs in {path}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Official repository directory")
    parser.add_argument("--out", default="evaluation/data/t2i_reasonbench/records.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    records = []
    for dimension, filename in PROMPT_FILES.items():
        prompts = indexed(args.source / "prompts" / f"{filename}.json")
        questions = indexed(args.source / "deepseek_evaluation_qs" / f"evaluation_{dimension}.json")
        if prompts.keys() != questions.keys():
            raise ValueError(f"{dimension}: prompt and evaluation IDs differ")
        for number, prompt in sorted(prompts.items()):
            identifier = f"{dimension}/{number:04d}"
            criteria = {key: questions[number][key] for key in TURNS[dimension]}
            records.append({"id": identifier, "prompt": prompt["prompt"],
                            "outputs": [f"{dimension}__{number:04d}.png"], "seeds": [args.seed + len(records)],
                            "meta": {"dimension": dimension, "criteria": criteria}})
    write_jsonl(args.out, records)
    print(f"{len(records)} records written to {args.out}")


if __name__ == "__main__":
    main()
