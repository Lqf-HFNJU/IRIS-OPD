# Evaluation protocol reference: https://github.com/KaiyueSun98/T2I-ReasonBench/tree/main/evaluation/Qwen2.5-VL
# Thanks to the T2I-ReasonBench authors for their contributions.
"""Direct multi-turn T2I-ReasonBench judgments."""

from evaluation.judge import JudgeRefused, completion_text, image_url
from .metrics import item_scores
from .prompts import TURNS, first_turn, parse_scores, question


def ask(client, model, messages, parse):
    last_error = None
    for attempt in range(4):
        arguments = {
            "model": model,
            "messages": messages,
            "max_tokens": 1000,
            "temperature": 0.7 if attempt else 0.0,
            "extra_body": {"repetition_penalty": 1.05},
        }
        if attempt:
            arguments["seed"] = attempt
        response = client.chat.completions.create(**arguments, timeout=900)
        try:
            text = completion_text(response, allow_length=True)
            return parse(text), attempt
        except JudgeRefused:
            raise
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as error:
            last_error = error
    raise ValueError("The judge did not return a usable score after four attempts") from last_error


def evaluate_image(client, model, record, path):
    metadata = record["meta"]
    dimension = metadata["dimension"]
    if dimension not in TURNS:
        raise ValueError(f"Unknown reasoning dimension: {dimension}")
    base = {"id": record["id"], "dimension": dimension}
    messages = first_turn(image_url(path))
    scores, retries, mismatch = {}, 0, False
    try:
        description, _ = ask(client, model, messages, lambda text: text)
        for key in TURNS[dimension]:
            criteria = metadata["criteria"][key]
            turn = messages + [
                {"role": "assistant", "content": description},
                {"role": "user", "content": [{"type": "text", "text": question(criteria)}]},
            ]
            values, used = ask(client, model, turn, parse_scores)
            scores[key] = values
            retries += used
            mismatch |= len(values) != len([key for key in criteria if key.startswith("q")])
    except ValueError as error:
        return {**base, "status": "unusable", "reason": str(error), "scores": scores}
    accuracy, quality = item_scores(dimension, scores)
    return {
        **base,
        "status": "ok",
        "scores": scores,
        "acc": accuracy,
        "qual": quality,
        "retries": retries,
        "length_mismatch": mismatch,
        "description": description,
    }
