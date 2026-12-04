# Reference: https://github.com/ByteDance-Seed/Bagel/tree/main/eval/gen/kris
# Thanks to the BAGEL and KRIS-Bench authors for their contributions.
# Copyright (c) 2025 mercurystraw
# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

"""KRIS category prompts, image ordering and score extraction."""
import base64
import io
import json
import re
from . import prompts

KRIS_KNOWLEDGE = (
    "abstract_reasoning",
    "mathematics",
    "practical_knowledge",
    "medicine",
    "rule-based_reasoning",
    "biology",
    "geography",
    "chemistry",
    "humanities",
    "physics",
)


KRIS_COMMON = (
    "count_change",
    "color_change",
    "anomaly_correction",
    "position_movement",
    "size_adjustment",
    "part_completion",
    "multi-instruction_execution",
)


METRIC_KEYS = {
    "consistency": ("consistency_score",),
    "instruction_following": ("instruction_score",),
    "image_quality": ("quality_score",),
    "dual_score": ("instruction_score", "knowledge_score"),
}


def group_for(category):
    if category in KRIS_KNOWLEDGE:
        return "knowledge"
    if category in KRIS_COMMON:
        return "common"
    return {
        "multi-element_composition": "multi",
        "temporal_prediction": "temporal",
        "viewpoint_change": "view",
    }[category]


def b64(data):
    return base64.b64encode(data).decode("utf-8")


def jpeg_q85(data):
    from PIL import Image

    stream = io.BytesIO()
    with Image.open(io.BytesIO(data)) as image:
        image.convert("RGB").save(stream, format="JPEG", quality=85)
    return b64(stream.getvalue())


def image_part(encoded):
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}}


def message(prompt, labelled):
    content = [{"type": "text", "text": prompt}]
    for label, encoded in labelled:
        content += [{"type": "text", "text": label}, image_part(encoded)]
    return content


def temporal_frames(names):
    numbers = [
        int(match.group(2))
        for match in (re.search("(\\d+)-(\\d+)", name) for name in names)
        if match
    ]
    missing = {1, 2, 3, 4} - set(numbers)
    predicted = list(missing)[0] if len(missing) == 1 else max(numbers) + 1 if numbers else 1
    return (numbers, predicted)


def payload(model, content):
    return {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "stream": False,
        "max_tokens": 1000,
    }


def checked(metric, parser):

    def parse(text):
        value = parser(text)
        scores = (
            {k: value.get(k) for k in METRIC_KEYS[metric]}
            if isinstance(value, dict)
            else {METRIC_KEYS[metric][0]: value}
        )
        for key, score in scores.items():
            if score is None or not isinstance(score, int) or (not 1 <= score <= 5):
                raise ValueError(f"KRIS {key} = {score!r}")
        return scores

    return parse


def extract_json_block(text):
    stack = []
    start = None
    for i, c in enumerate(text):
        if c == "{":
            if start is None:
                start = i
            stack.append("{")
        elif c == "}":
            if stack:
                stack.pop()
                if not stack and start is not None:
                    return text[start : i + 1]
    return None


def parse_single(text, key, *, knowledge=False, generic=False):
    """Keep KRIS's JSON-first parser and its ordered score-pattern fallbacks."""
    match = re.search(r"\{[^{}]*" + re.escape(key) + r"[^{}]*\}", text, re.DOTALL)
    if match:
        try:
            value = json.loads(match.group(0)).get(key)
            value = int(value) if value is not None else None
            if value is not None or knowledge:
                return value
        except (ValueError, TypeError, AttributeError):
            pass
    patterns = [] if generic else [key.replace("_", r"[_\s]*") + r"\s*[:：]?\s*([1-5])"]
    patterns += [r"([1-5])\s*/\s*5", r"([1-5])\s+out\s+of\s+5", r"\b([1-5])\b"]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
        if match:
            return int(match.group(1))
    return None


def parse_dual_scores(text):
    try:
        data = json.loads(text)
    except ValueError:
        block = extract_json_block(text)
        try:
            data = json.loads(block) if block else None
        except ValueError:
            data = None
    keys = ("instruction_score", "knowledge_score")
    if data:
        return {key: int(data[key]) if data.get(key) is not None else None for key in keys}
    values = {}
    for key in keys:
        pattern = r'"?' + key.replace("_", r"[_\s]*") + r'"?\s*:\s*([1-5])'
        match = re.search(pattern, text, re.IGNORECASE)
        values[key] = int(match.group(1)) if match else None
    return values


def calls(record, edit_bytes, source_bytes, gt_bytes=None):
    meta = record.get("meta") or {}
    category = meta.get("type") or meta.get("category")
    item = meta["item"]
    instruct = item.get("ins_en", "")
    explain = item.get("explain_en", "")
    group = group_for(category)
    if group == "temporal":
        refs = [jpeg_q85(d) for d in source_bytes]
        edit = jpeg_q85(edit_bytes)
    else:
        refs = [b64(d) for d in source_bytes]
        edit = b64(edit_bytes)
    if group == "common":
        return [
            (
                "consistency",
                message(
                    prompts.prompt_consist.format(instruct=instruct),
                    [("This is the original image:", refs[0]), ("This is the edited image:", edit)],
                ),
                lambda t: parse_single(t, "consistency_score"),
            ),
            (
                "instruction_following",
                message(
                    prompts.prompt_instruction_following.format(instruct=instruct),
                    [("This is the original image:", refs[0]), ("This is the edited image:", edit)],
                ),
                lambda t: parse_single(t, "instruction_score"),
            ),
            (
                "image_quality",
                message(prompts.prompt_quality, [("This is the original image:", edit)]),
                lambda t: parse_single(t, "quality_score"),
            ),
        ]
    if group == "knowledge":
        return [
            (
                "consistency",
                message(
                    prompts.prompt_consist.format(instruct=instruct),
                    [("This is the original image:", refs[0]), ("This is the edited image:", edit)],
                ),
                lambda t: parse_single(t, "consistency_score", knowledge=True),
            ),
            (
                "dual_score",
                message(
                    prompts.prompt_dual_evaluation.format(instruct=instruct, explanation=explain),
                    [("This is the original image:", refs[0]), ("This is the edited image:", edit)],
                ),
                parse_dual_scores,
            ),
            (
                "image_quality",
                message(prompts.prompt_quality, [("This is the edited image:", edit)]),
                lambda t: parse_single(t, "quality_score", knowledge=True),
            ),
        ]
    if group == "view":
        if gt_bytes is None:
            raise SystemExit(f"{record['id']}: viewpoint_change needs its ground-truth image")
        ground_truth = b64(gt_bytes)
        return [
            (
                "consistency",
                message(
                    prompts.prompt_consist.format(instruct=instruct),
                    [("This is the original image:", refs[0]), ("This is the edited image:", edit)],
                ),
                lambda t: parse_single(t, "consistency_score"),
            ),
            (
                "instruction_following",
                message(
                    prompts.prompt_view_instruction_following.format(instruct=instruct),
                    [
                        ("This is the original image:", refs[0]),
                        ("This is the edited image:", edit),
                        ("This is the ground truth image:", ground_truth),
                    ],
                ),
                lambda t: parse_single(t, "instruction_score"),
            ),
            (
                "image_quality",
                message(prompts.prompt_quality, [("This is the edited image:", edit)]),
                lambda t: parse_single(t, "quality_score"),
            ),
        ]
    if group == "multi":
        labelled = [(f"Reference Image {i}:", e) for i, e in enumerate(refs, start=1)] + [
            ("Predicted Image:", edit)
        ]

        def multi(key):
            return lambda t: parse_single(t, key, generic=True)

        return [
            (
                "consistency",
                message(prompts.prompt_consist_multi.format(instruct=instruct), labelled),
                multi("consistency_score"),
            ),
            (
                "instruction_following",
                message(prompts.prompt_instruction_multi.format(instruct=instruct), labelled),
                multi("instruction_score"),
            ),
            (
                "image_quality",
                message(prompts.prompt_quality, [("This is the image to evaluate:", edit)]),
                multi("quality_score"),
            ),
        ]
    numbers, predicted = temporal_frames(meta["ori_names"])
    frames = sorted(
        [(n, e, "Reference") for n, e in zip(numbers, refs)] + [(predicted, edit, "Generated")],
        key=lambda f: f[0],
    )
    labelled = [(f"Frame {n} ({kind}):", e) for n, e, kind in frames]

    def temporal(key):
        return lambda t: parse_single(t, key, generic=True)

    return [
        (
            "consistency",
            message(
                prompts.prompt_consist_temporal.format(N=predicted, instruct=instruct), labelled
            ),
            temporal("consistency_score"),
        ),
        (
            "instruction_following",
            message(
                prompts.prompt_instruction_temporal.format(N=predicted, instruct=instruct),
                labelled,
            ),
            temporal("instruction_score"),
        ),
        (
            "image_quality",
            message(prompts.prompt_quality, [("This is the image to evaluate:", edit)]),
            temporal("quality_score"),
        ),
    ]
