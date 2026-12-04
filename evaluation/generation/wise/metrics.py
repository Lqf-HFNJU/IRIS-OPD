# Metric protocol reference: https://github.com/PKU-YuanGroup/WISE/blob/main/calculate_verified.py
# Thanks to the WISE authors for their contributions.
"""Benchmark score aggregation."""

from collections import defaultdict


def score(rows):
    scores = [float(r["score"]) for r in rows]
    by_subset = defaultdict(list)
    for row in rows:
        by_subset[str(row.get("subset", ""))].append(float(row["score"]))
    details = [{"id": r["id"], "subset": r.get("subset"), "score": float(r["score"])} for r in rows]
    return (
        {
            "wise_verified": sum(scores) / len(scores) if scores else 0.0,
            "count": len(scores),
            "by_subset": {
                k: {"count": len(v), "score": sum(v) / len(v)} for k, v in sorted(by_subset.items())
            },
        },
        details,
    )
