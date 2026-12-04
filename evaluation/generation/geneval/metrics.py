# Metric protocol reference: https://github.com/ByteDance-Seed/Bagel/blob/main/eval/gen/geneval/evaluation/summary_scores.py
# Thanks to the GenEval and BAGEL authors for their contributions.
"""Benchmark score aggregation."""

from pathlib import Path


def score(rows):
    by_tag: dict[str, list[float]] = {}
    for row in rows:
        by_tag.setdefault(row["tag"], []).append(float(bool(row["correct"])))
    if not by_tag:
        raise SystemExit("no rows in results.jsonl -- did the evaluator run?")
    tags = {tag: sum(v) / len(v) for tag, v in by_tag.items()}
    total = sum((len(v) for v in by_tag.values()))
    correct = sum((sum(v) for v in by_tag.values()))
    details = [
        {
            "image": Path(r["filename"]).name if "filename" in r else None,
            "tag": r["tag"],
            "correct": bool(r["correct"]),
        }
        for r in rows
    ]
    return (
        {
            "overall": sum(tags.values()) / len(tags),
            "by_tag": tags,
            "images": total,
            "correct_images": correct / total if total else 0.0,
        },
        details,
    )
