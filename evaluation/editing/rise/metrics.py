# Reference: https://github.com/ByteDance-Seed/Bagel/blob/main/eval/gen/rise/gpt_eval.py
# Thanks to the BAGEL and RISEBench authors for their contributions.
# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

"""RISE weighted scores and complete-example accuracy."""


def rise_dimensions(item, judged):
    if item["category"] == "logical_reasoning":
        return {
            "ApprConsistency": 4 * min(judged["judge1"], 1) + 1,
            "Reasoning": 4 * min(judged["judge2"], 1) + 1,
            "VisualPlausibility": None,
        }
    return {
        "ApprConsistency": judged.get("judge1"),
        "Reasoning": judged["judge2"],
        "VisualPlausibility": judged["judge3"],
    }


def rise_score(item, dims):
    cons, rea, qua = (dims["ApprConsistency"], dims["Reasoning"], dims["VisualPlausibility"])
    if item["category"] == "logical_reasoning":
        score = 0.3 * cons + 0.7 * rea
    elif item.get("consistency_free") == "True":
        score = 0.2 * qua + 0.8 * rea
    else:
        score = 0.3 * cons + 0.5 * rea + 0.2 * qua
    if rea == 1:
        score = max(1, score * 0.5)
    return score


def rise_complete(item, dims):
    if item["category"] == "logical_reasoning":
        return int(dims["ApprConsistency"] == 5 and dims["Reasoning"] == 5)
    if item.get("consistency_free") == "True":
        return int(dims["Reasoning"] == 5 and dims["VisualPlausibility"] == 5)
    return int(
        dims["ApprConsistency"] == 5
        and dims["Reasoning"] == 5
        and (dims["VisualPlausibility"] == 5)
    )


DIMENSIONS = ("Reasoning", "ApprConsistency", "VisualPlausibility")


def _mean(values):
    usable = [v for v in values if v is not None]
    return sum(usable) / len(usable) if usable else None


def _block(rows):
    if not rows:
        return {}
    scored = [r["score"] for r in rows if r.get("score") is not None]
    mean = sum(scored) / len(scored) if scored else None
    return {
        "accuracy": 100.0 * sum((r.get("complete", 0) for r in rows)) / len(rows),
        "score": mean,
        "score_percentage": 25.0 * (mean - 1) if mean is not None else None,
        "count": len(rows),
    }


def _summary(rows):

    def groups(key):
        return {k: _block([r for r in rows if r[key] == k]) for k in sorted({r[key] for r in rows})}

    dims = {d: _mean([r.get("dims", {}).get(d) for r in rows]) for d in DIMENSIONS}
    return dict(
        _block(rows),
        by_category=groups("category"),
        by_subtask=groups("subtask"),
        dimension_means=dims,
    )


def score(rows, exclude=()):
    exclude = set(exclude)
    metrics = _summary(rows)
    metrics.update(
        overall=metrics["accuracy"],
        unusable=sorted((r["id"] for r in rows if r.get("status") != "ok")),
        retried=sum((1 for r in rows if r.get("retries"))),
    )
    if exclude:
        kept = [r for r in rows if r["id"] not in exclude]
        metrics["excluded_view"] = dict(
            _summary(kept), excluded=sorted(exclude & {r["id"] for r in rows})
        )
    details = [
        {
            "id": r["id"],
            "category": r.get("category"),
            "subtask": r.get("subtask"),
            "status": r.get("status"),
            "score": r.get("score"),
            "complete": r.get("complete"),
        }
        for r in rows
    ]
    return (metrics, details)
