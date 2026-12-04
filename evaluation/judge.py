"""Small helpers for benchmarks that use an OpenAI-compatible judge."""

import base64
import json
import mimetypes
import os
from pathlib import Path


class JudgeRefused(ValueError):
    """The judge declined this request."""


def make_client(api_key=None, base_url=None):
    from openai import OpenAI

    base_url = base_url or os.environ.get("OPENAI_BASE_URL")
    api_key = api_key or os.environ.get("OPENAI_API_KEY")
    if not api_key and base_url:
        api_key = "EMPTY"
    return OpenAI(api_key=api_key, base_url=base_url, timeout=120, max_retries=5)


def completion_text(response, *, allow_length=False):
    body = response if isinstance(response, dict) else response.model_dump()
    choices = body.get("choices", [])
    if len(choices) != 1:
        raise ValueError("The judge must return exactly one completion")
    choice = choices[0]
    message = choice.get("message", {})
    allowed = {"stop", "length"} if allow_length else {"stop"}
    if message.get("refusal") or choice.get("finish_reason") == "content_filter":
        raise JudgeRefused("The judge refused this request")
    if choice.get("finish_reason") not in allowed:
        raise ValueError("The judge did not complete its response")
    text = message.get("content")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("The judge returned an empty response")
    return text


def image_url(path):
    path = Path(path)
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    content = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{content}"


def ask(client, label, body, parse):
    """Re-ask malformed judgments at most three times; never invent a score."""
    from openai import BadRequestError

    last = None
    for attempt in range(4):
        try:
            response = client.chat.completions.create(**body)
        except BadRequestError as error:
            detail = json.dumps(error.body, ensure_ascii=False, default=str).lower()
            if any(
                marker in detail
                for marker in (
                    "contentpolicyviolation",
                    "content_policy_violation",
                    "content_filter",
                    "responsibleaipolicyviolation",
                    "content management policy",
                    "content policy",
                )
            ):
                raise JudgeRefused(f"{label}: judge content-policy refusal") from error
            raise
        try:
            text = completion_text(response, allow_length=True)
            return parse(text), attempt
        except JudgeRefused:
            raise
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as error:
            last = error
    raise ValueError(f"{label}: unusable after three re-asks ({last})")
