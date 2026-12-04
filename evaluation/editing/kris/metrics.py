# Reference: https://github.com/ByteDance-Seed/Bagel/blob/main/eval/gen/kris/summarize.py
# Thanks to the BAGEL and KRIS-Bench authors for their contributions.
# Copyright (c) 2025 mercurystraw
# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

"""KRIS metric normalization and category aggregation."""

KRIS_TYPES = {
    "Attribute Perception": [
        "count_change",
        "color_change",
        "size_adjustment",
        "part_completion",
        "anomaly_correction",
    ],
    "Spatial Perception": ["viewpoint_change", "position_movement"],
    "Temporal Prediction": ["temporal_prediction"],
    "Social Science": ["humanities", "practical_knowledge"],
    "Natural Science": ["biology", "chemistry", "geography", "medicine", "mathematics", "physics"],
    "Logical Reasoning": ["abstract_reasoning", "rule-based_reasoning"],
    "Instruction Decomposition": ["multi-element_composition", "multi-instruction_execution"],
}


KRIS_META = {
    "Factual Knowledge": ["Attribute Perception", "Spatial Perception", "Temporal Prediction"],
    "Conceptual Knowledge": ["Social Science", "Natural Science"],
    "Procedural Knowledge": ["Logical Reasoning", "Instruction Decomposition"],
}


SHORT = {
    "consistency_score": "VC",
    "quality_score": "VQ",
    "instruction_score": "IF",
    "knowledge_score": "KP",
}

PER_TYPE_METRICS = {
    "Attribute Perception": ["consistency_score", "quality_score", "instruction_score"],
    "Spatial Perception": ["consistency_score", "quality_score", "instruction_score"],
    "Temporal Prediction": ["consistency_score", "quality_score", "instruction_score"],
    "Social Science": [
        "consistency_score",
        "quality_score",
        "instruction_score",
        "knowledge_score",
    ],
    "Natural Science": [
        "consistency_score",
        "quality_score",
        "instruction_score",
        "knowledge_score",
    ],
    "Logical Reasoning": [
        "consistency_score",
        "quality_score",
        "instruction_score",
        "knowledge_score",
    ],
    "Instruction Decomposition": ["consistency_score", "quality_score", "instruction_score"],
}


def metrics_for(category, types, per_type_metrics):
    for b_type, items in types.items():
        if category in items:
            return per_type_metrics[b_type]
    raise SystemExit(f"KRIS category {category!r} is not in the KRIS categories")


def score(rows, exclude=()):
    types, meta_table, short, per_type_metrics = KRIS_TYPES, KRIS_META, SHORT, PER_TYPE_METRICS
    exclude = set(exclude)
    ok = [r for r in rows if r.get("status") == "ok" and r["id"] not in exclude]
    per_type, flat, subitems = ({}, {}, {})
    for b_type, categories in types.items():
        for category in categories:
            members = [r for r in ok if r["category"] == category]
            values = {}
            for row in members:
                for key in metrics_for(category, types, per_type_metrics):
                    norm = (row["scores"][key] - 1) * 25
                    values.setdefault(key, []).append(norm)
                    per_type.setdefault(b_type, {}).setdefault(key, []).append(norm)
                    flat.setdefault(b_type, []).append(norm)
            if values:
                subitems[category] = {short[k]: sum(v) / len(v) for k, v in values.items()} | {
                    "count": len(members)
                }
    categories = {}
    for b_type in types:
        if b_type in per_type:
            categories[b_type] = {short[k]: sum(v) / len(v) for k, v in per_type[b_type].items()}
            categories[b_type]["AVG"] = sum(flat[b_type]) / len(flat[b_type])
    meta = {}
    for name, children in meta_table.items():
        values = [v for c in children for v in flat.get(c, [])]
        if values:
            meta[name] = sum(values) / len(values)
    everything = [v for b in types for v in flat.get(b, [])]
    details = [
        {
            "id": r["id"],
            "category": r.get("category"),
            "status": r.get("status"),
            "scores": r.get("scores"),
        }
        for r in rows
    ]
    return (
        {
            "overall": sum(everything) / len(everything) if everything else None,
            "categories": categories,
            "meta": meta,
            "subitems": subitems,
            "scored": len(ok),
            "count": len(rows),
            "excluded": sorted(exclude & {r["id"] for r in rows}),
            "unusable": sorted((r["id"] for r in rows if r.get("status") != "ok")),
            "retried": sum((1 for r in ok if r.get("retries"))),
        },
        details,
    )


def expected_metrics(category):
    return metrics_for(category, KRIS_TYPES, PER_TYPE_METRICS)
