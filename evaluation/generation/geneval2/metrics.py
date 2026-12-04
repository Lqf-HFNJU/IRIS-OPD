# Metric protocol reference: https://github.com/facebookresearch/GenEval2/blob/main/evaluation.py
# Thanks to the GenEval 2 authors for their contributions.
"""Benchmark score aggregation."""

import math


def geometric_mean(values):
    if not values:
        raise ValueError("empty atom list")
    if any((v < 0 for v in values)):
        raise ValueError("negative atom score")
    if any((v == 0 for v in values)):
        return 0.0

    return math.exp(sum((math.log(v) for v in values)) / len(values))


def score(atoms, ids=None):
    details = []
    for i, values in enumerate(atoms):
        values = [float(v) for v in values]
        details.append(
            {
                "id": ids[i] if ids else i,
                "atoms": values,
                "gm": geometric_mean(values),
                "am": sum(values) / len(values),
            }
        )
    return (
        {
            "soft_tifa_gm": 100.0 * sum((r["gm"] for r in details)) / len(details),
            "soft_tifa_am": 100.0 * sum((r["am"] for r in details)) / len(details),
            "count": len(details),
        },
        details,
    )
