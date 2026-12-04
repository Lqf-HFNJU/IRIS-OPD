# References: https://github.com/ByteDance-Seed/Bagel/blob/main/eval/gen/gedit/viescore/utils.py
# https://github.com/ByteDance-Seed/Bagel/blob/main/eval/gen/gedit/viescore/mllm_tools/openai.py
# Thanks to the BAGEL and VIEScore authors for their contributions.
# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0 AND MIT

"""Direct semantic-consistency and perceptual-quality judgments."""
import base64
import io
import json
import math
import re
from .prompts import SEMANTIC as SEMANTIC, QUALITY as QUALITY

MAX_TOKENS = 1400


def fix_json(input_str):
    # Add double quotes around keys using regex
    fixed_str = re.sub(r"(\w+):", r'"\1":', input_str)

    # Add double quotes around string values if necessary and wrap int/float values in []
    def format_value(match):
        key, value, comma = match.groups()
        value = value.strip()
        # Check if value is an integer or float
        if re.match(r"^-?\d+(\.\d+)?$", value):
            value = f"[{value}]"
        # Check if value is a boolean or null
        elif re.match(r"^(true|false|null)$", value, re.IGNORECASE):
            pass  # leave as is
        else:
            # Add quotes around string values
            value = f'"{value}"'
        return f"{key}: {value}{comma}"

    fixed_str = re.sub(r'(".*?"):(.*?)(,|})', format_value, fixed_str)

    return fixed_str


def jpeg_b64(image):
    from PIL import ImageOps

    image = ImageOps.exif_transpose(image).convert("RGB")
    stream = io.BytesIO()
    image.save(stream, format="JPEG")
    return base64.b64encode(stream.getvalue()).decode("utf-8")


def payload(model, text, images):
    content = [{"type": "text", "text": text}]
    content += [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{jpeg_b64(i)}"}}
        for i in images
    ]
    return {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": MAX_TOKENS,
    }


def parse_scores(text):
    delimiter = "||V^=^V||"
    if text.count(delimiter) == 2:
        body = text[text.find(delimiter) + len(delimiter) : text.rfind(delimiter)]
    else:
        start, end = text.find("{"), text.rfind("}") + 1
        if start >= 0 and end:
            body = text[start:end]
        else:
            candidate = text[text.find("[") : text.rfind("]") + 1]
            if re.fullmatch(r"\[\d+, ?\d+\]", candidate):
                body = json.dumps({"score": json.loads(candidate)})
            else:
                try:
                    value = int(text)
                except ValueError:
                    raise ValueError("VIEScore verdict contains no scores") from None
                if not 0 <= value <= 10:
                    raise ValueError("VIEScore score is outside 0–10")
                body = json.dumps({"score": [value]})
    body = body.strip().replace("\n", "")
    try:
        parsed = json.loads(body)
        values = parsed["score"]
        if not isinstance(values, list):
            values = [values]
    except (ValueError, KeyError, TypeError):
        parsed = json.loads(fix_json(body))
        values = parsed.get("score") if isinstance(parsed, dict) else None
    if (
        not isinstance(values, list)
        or not values
        or any(
            type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 10
            for value in values
        )
    ):
        raise ValueError("VIEScore verdict did not parse")
    return values
