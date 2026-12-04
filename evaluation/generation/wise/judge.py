# Scoring protocol reference: https://github.com/PKU-YuanGroup/WISE/blob/main/vllm_eval.py
# Thanks to the WISE authors for their contributions.
"""Binary WISE-Verified judgments through an OpenAI-compatible endpoint."""

import re

from evaluation.judge import completion_text, image_url
from .prompts import messages


def extract_score(text):
    match = re.search(r"\*{0,2}Score\*{0,2}\s*[::]?\s*([01])\b", text, re.IGNORECASE)
    if match:
        return float(match.group(1))
    values = re.findall(r"(?m)^\s*([01])\s*$", text)
    if len(values) == 1:
        return float(values[0])
    raise ValueError("The WISE judge did not return a binary score")


def evaluate_image(client, model, metadata, image, protocol, timeout=300):
    request = messages(metadata, image_url(image), protocol)
    last_error = None
    for _ in range(3):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=request,
                temperature=0.0,
                max_tokens=500,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                timeout=timeout,
            )
            text = completion_text(response, allow_length=True)
            text = re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL)
            text = re.sub(r"</think>\s*", "", text).strip()
            return {"score": extract_score(text), "evaluation": text}
        except Exception as error:
            last_error = error
    raise ValueError(
        f"WISE item {metadata['prompt_id']}: judge failed after three attempts"
    ) from last_error
