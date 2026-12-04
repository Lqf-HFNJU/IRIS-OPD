# Metric protocol reference: https://github.com/TencentQQGYLab/ELLA/blob/main/dpg_bench/compute_dpg_bench.py
# Thanks to the ELLA/DPG-Bench authors for their contributions.
"""Benchmark score aggregation."""

import math


def score(rows):
    ids = [str(r["id"]) for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate prompt ids in results.jsonl")
    scores = []
    for row in rows:
        value = row["score"]
        if not isinstance(value, (int, float)) or not math.isfinite(value) or (not 0 <= value <= 1):
            raise SystemExit(f"prompt {row['id']}: score {value!r} outside [0, 1]")
        scores.append(float(value))
    answers = sum((len(r.get("answers", [])) for r in rows))
    details = [{"id": r["id"], "score": float(r["score"])} for r in rows]
    return (
        {"dpg_score": 100.0 * sum(scores) / len(scores), "count": len(scores), "answers": answers},
        details,
    )
