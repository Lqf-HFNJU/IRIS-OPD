# References: https://github.com/ByteDance-Seed/Bagel/blob/main/eval/gen/rise/gpt_eval.py
# https://github.com/ByteDance-Seed/Bagel/blob/main/eval/gen/rise/utils.py
# Thanks to the BAGEL and RISEBench authors for their contributions.
# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

"""RISE task routing and direct judge requests."""
import base64
import io
import math
import re
from . import prompts


def encode_image_to_base64(img, target_size=-1, fmt="JPEG"):
    # if target_size == -1, will not do resizing
    # else, will set the max_size ot (target_size, target_size)
    if img.mode in ("RGBA", "P"):
        img = img.convert("RGB")
    if target_size > 0:
        img.thumbnail((target_size, target_size))
    img_buffer = io.BytesIO()
    img.save(img_buffer, format=fmt)
    image_data = img_buffer.getvalue()
    ret = base64.b64encode(image_data).decode("utf-8")
    return ret


def image_part(data):
    from PIL import Image

    with Image.open(io.BytesIO(data)) as image:
        image.load()
        encoded = encode_image_to_base64(image, target_size=768)
    return {
        "type": "image_url",
        "image_url": {"url": f"data:image/jpeg;base64,{encoded}", "detail": "high"},
    }


def payload(model, text, images):
    content = [{"type": "text", "text": text}] + [image_part(d) for d in images]
    return {
        "model": model,
        "stream": False,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 4096,
        "n": 1,
        "temperature": 0,
    }


def _isna(value):
    return value is None or (isinstance(value, float) and math.isnan(value))


def rise_plan(item):
    has = lambda key: not _isna(item.get(key))
    instruct, category = (item["instruction"], item["category"])
    require = False
    if category in ("temporal_reasoning", "causal_reasoning"):
        img1 = "image"
        if has("reasoning_img"):
            require, rea = (
                True,
                prompts.prompt_reasoning_w_input.format(
                    instruct=instruct, reference=item["reference"]
                ),
            )
        else:
            rea = prompts.prompt_reasoning.format(instruct=instruct, reference=item["reference"])
        cons, qua = (prompts.prompt_consist.format(instruct=instruct), prompts.prompt_generation)
    elif category == "spatial_reasoning":
        img1 = "image"
        if has("reference_img"):
            require, img1, rea = (
                True,
                "reference_img",
                prompts.prompt_spatial_ref_img.format(instruct=instruct),
            )
        elif has("reasoning_img"):
            require, rea = (
                True,
                prompts.prompt_spatial_ref_w_input.format(
                    instruct=instruct, reference=item["reference"]
                ),
            )
        else:
            rea = prompts.prompt_spatial_ref.format(instruct=instruct, reference=item["reference"])
        cons, qua = (
            prompts.prompt_spatial_cons.format(instruct=instruct),
            prompts.prompt_spatial_qual,
        )
    elif category == "logical_reasoning":
        qua = None
        if has("reference_txt"):
            img1 = "image"
            cons = prompts.prompt_logical_cons_ans.format(
                instruct=instruct, reference=item["reference_txt"]
            )
            rea = prompts.prompt_logical_txt.format(
                instruct=instruct, reference=item["reference_txt"]
            )
        elif has("reference_img"):
            require, img1 = (True, "reference_img")
            cons = prompts.prompt_logical_cons.format(instruct=instruct)
            rea = prompts.prompt_logical_img_wo_q
        else:
            raise ValueError(f"RISE {item['index']}: logical item without a reference")
    else:
        raise ValueError(f"RISE {item['index']}: unknown category")
    jobs = {"judge2": rea}
    if not has("consistency_free"):
        jobs["judge1"] = cons
    if qua is not None:
        jobs["judge3"] = qua
    return (img1, jobs, require)


def rise_extract(answer):
    for pattern in (
        "\\*?\\*?Final Score\\*?\\*?:?\\s*([\\d*\\s,\\n]*)",
        "\\*?\\*?Final Scores\\*?\\*?:?\\s*([\\d*\\s,\\n]*)",
    ):
        for match in re.findall(pattern, answer, re.IGNORECASE):
            numbers = re.findall("\\d+", match.replace("\n", " "))
            if numbers:
                return int(numbers[0])
    return None


def rise_parser(category):

    def parse(text):
        value = rise_extract(text)
        if value is None:
            raise ValueError('no integer after "Final Score"')
        if category != "logical_reasoning" and (not 1 <= value <= 5):
            raise ValueError(f"score {value} outside 1-5")
        return value

    return parse
