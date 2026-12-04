# Scoring protocol references: https://github.com/yuweihao/MM-Vet/blob/main/mm-vet_evaluator.py
# https://github.com/yuweihao/MM-Vet/blob/main/v2/mm-vet-v2_evaluator.py
# Thanks to the MM-Vet authors for their contributions.
"""MM-Vet numeric grading and format retries, shared with MM-Vet v2."""

from __future__ import annotations

import re

from evaluation.judge import completion_text

NUMBER = "(?:0(?:\\.\\d+)?|1(?:\\.0+)?)"
CAP128 = re.compile(
    "\\s*(?:Correctness:\\s*)?(?:(" + NUMBER + ")|\\*\\*(" + NUMBER + ")\\*\\*)\\s*", re.I
)
V1_RETRY_SUFFIX = "\nPredict the correctness of the answer (digit): "
V2_RETRY_SUFFIX = "\n\nPredict the correctness of the answer (digit): "
RETRY_TEMPERATURES = (0.0, 0.5, 1.0, 1.5)


def _cap3(response):
    text = completion_text(response, allow_length=True)
    score = float(text.split(" ")[0].strip())
    if not 0.0 <= score <= 1.0:
        raise ValueError("score outside [0,1]")
    return score


def _cap128(body):
    match = CAP128.fullmatch(completion_text(body))
    if match is None:
        raise ValueError("not a whole-response correctness number")
    return float(match.group(1) or match.group(2))


def grade(client, content, model, retry_suffix, trace=None):
    def request(payload):
        response = client.chat.completions.create(**payload)
        if trace is not None:
            body = response if isinstance(response, dict) else response.model_dump()
            trace.append({
                "model": body.get("model", model),
                "max_tokens": payload["max_tokens"],
                "temperature": payload["temperature"],
                "choices": body.get("choices", []),
            })
        return response

    payload = {
        "model": model,
        "max_tokens": 3,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": content}],
    }
    try:
        return (_cap3(request(payload)), "cap3")
    except (ValueError, KeyError, IndexError):
        pass
    try:
        return (_cap128(request(dict(payload, max_tokens=128))), "cap128")
    except (ValueError, KeyError, IndexError):
        pass
    retry = dict(payload, messages=[{"role": "user", "content": content + retry_suffix}])
    for attempt, temperature in enumerate(RETRY_TEMPERATURES, 1):
        try:
            body = request(dict(retry, temperature=temperature))
            return (_cap3(body), "official_retry")
        except (ValueError, KeyError, IndexError):
            pass
    return (0.0, "official_zero")
