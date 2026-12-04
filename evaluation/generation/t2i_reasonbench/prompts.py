# Prompt and parsing reference: https://github.com/KaiyueSun98/T2I-ReasonBench/tree/main/evaluation/Qwen2.5-VL
# Thanks to the T2I-ReasonBench authors for their contributions.
"""T2I-ReasonBench multi-turn prompts and score parsing."""

import json
import math
import re

TURNS = {
    "idiom": ("reason_evaluation", "quality_evaluation"),
    "textual_image": ("reason_evaluation", "quality_evaluation"),
    "entity": ("entity_evaluation", "other_details_evaluation", "quality_evaluation"),
    "scientific": ("scientific_evaluation", "other_details_evaluation", "quality_evaluation"),
}

QUESTION = 'Based on the image and your previous description, answer the following questions: q1, q2, ...\nFor each question, assign a score of 1, 0.5 or 0 according to the corresponding scoring criteria: c1, c2, ...\nHere are the questions and criteria: {criteria}\nCarefully consider the image and each question before responding, then provide your answer in json format:\n{{"reason": [your detailed reasoning], "score": [s1,s2, ...]"}}'


def first_turn(image_url):
    return [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_url}},
                {"type": "text", "text": "Describe this image."},
            ],
        }
    ]


def question(criteria):
    return QUESTION.format(criteria=str(criteria))


def parse_scores(text):
    match = re.search("\\{.*?\\}", text, re.DOTALL)
    if not match:
        raise ValueError("no JSON object")
    try:
        scores = [float(x) for x in json.loads(match.group(0))["score"]]
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"bad score list ({type(error).__name__})") from None
    if not scores or not all((math.isfinite(s) for s in scores)):
        raise ValueError("empty or non-finite score list")
    return scores
