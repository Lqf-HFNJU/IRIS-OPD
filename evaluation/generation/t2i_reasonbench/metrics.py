# Metric protocol reference: https://github.com/KaiyueSun98/T2I-ReasonBench/tree/main/evaluation/Qwen2.5-VL
# Thanks to the T2I-ReasonBench authors for their contributions.
"""Benchmark score aggregation."""

from .prompts import TURNS

DIMENSIONS = ("idiom", "textual_image", "entity", "scientific")


def item_scores(dimension, turn_scores):
    keys = TURNS[dimension]
    means = {k: sum(turn_scores[k]) / len(turn_scores[k]) for k in keys}
    if dimension in ("entity", "scientific"):
        accuracy = 0.7 * means[keys[0]] + 0.3 * means["other_details_evaluation"]
    else:
        accuracy = means["reason_evaluation"]
    return (accuracy, means["quality_evaluation"])


def score(rows, exclude=()):
    exclude = set(exclude)
    usable = [r for r in rows if r.get("status") == "ok" and r["id"] not in exclude]
    dims = {}
    for dimension in DIMENSIONS:
        members = [r for r in usable if r["dimension"] == dimension]
        if members:
            dims[dimension] = {
                "acc": 100.0 * sum((r["acc"] for r in members)) / len(members),
                "qual": 100.0 * sum((r["qual"] for r in members)) / len(members),
                "count": len(members),
            }
    if len(dims) != len(DIMENSIONS):
        missing = [d for d in DIMENSIONS if d not in dims]
        raise SystemExit(
            f"T2I-ReasonBench: no usable rows for {missing}. Overall is the mean of the four dimensions, so a missing one silently reweights the rest."
        )
    details = [
        {"id": r["id"], "dimension": r["dimension"], "acc": r["acc"], "qual": r["qual"]}
        for r in usable
    ]
    return (
        {
            "overall": sum((d["acc"] for d in dims.values())) / len(dims),
            "overall_qual": sum((d["qual"] for d in dims.values())) / len(dims),
            "all_dimensions_present": True,
            "scored": len(usable),
            "count": len(rows),
            "excluded": sorted(exclude & {r["id"] for r in rows}),
            "unusable": sorted((r["id"] for r in rows if r.get("status") != "ok")),
            "retried": sum((1 for r in usable if r.get("retries"))),
            "score_length_mismatch": sum((1 for r in usable if r.get("length_mismatch"))),
            "by_dimension": dims,
        },
        details,
    )
