"""Deterministic multiple-choice parsing, including final answers after reasoning."""

from __future__ import annotations

import copy
import re
import string
from functools import lru_cache
from types import SimpleNamespace

NO_ANSWER = "Z"
LETTERS = string.ascii_uppercase


@lru_cache(maxsize=None)
def _patterns(last: str):
    up = f"A-{last}"
    both = f"A-{last}a-{last.lower()}"
    return SimpleNamespace(
        LEADING=re.compile(
            f"^\\s*\\**\\s*(?:\\(\\s*([{up}])\\s*\\)|\\[\\s*([{up}])\\s*\\]|([{up}])\\s*[.):])(?:\\s|\\**|$)"
        ),
        EXPLICIT_HEAD=re.compile(
            f"^\\s*(?i:(?:the\\s+)?(?:correct\\s+)?(?:answer|option|choice)(?:\\s+is)?\\s*[:：]?\\s*)\\**\\s*[\\(\\[]?([{up}])(?=[\\s\\)\\].,:：;!*]|$)"
        ),
        WHOLE_LETTER=re.compile(f"^\\s*[*`]*\\s*[\\(\\[]?([{both}])[\\)\\]]?\\s*[*`]*[.!]?\\s*$"),
        WHOLE_EXPLICIT=re.compile(
            f"^\\s*[*`]*\\s*(?i:(?:the\\s+)?(?:final\\s+|correct\\s+)?(?:answer|option|choice)(?:\\s+is)?\\s*[:：]?\\s*)[*`]*\\s*[\\(\\[]?([{both}])[\\)\\]]?\\s*[*`]*[.!]?\\s*$"
        ),
        PATTERNS=[
            re.compile(
                f"^\\s*\\**\\s*(?:\\(\\s*([{up}])\\s*\\)|\\[\\s*([{up}])\\s*\\]|([{up}])\\s*[.):])(?=\\s|\\*|$)",
                re.M,
            ),
            re.compile(
                f"(?i:\\b(?:the\\s+)?(?:correct\\s+)?answer\\s*(?:is\\s*)?[:：]?\\s*)\\**\\s*[\\(\\[]?([{up}])(?=[\\s\\)\\].:：*]|$)"
            ),
            re.compile(f"\\(\\s*(?:option|choice)\\s+([{up}])\\s*\\)", re.I),
        ],
        CONCLUSION=re.compile(
            f"(?i:(?:\\b(?:therefore|thus|hence|so)\\s*,?\\s+(?:the\\s+)?(?:correct|final)\\s+answer|\\b(?:the\\s+)?final\\s+answer)\\s*(?:is\\s*)?[:：]?\\s*)\\**\\s*[\\(\\[]?([{up}])[\\)\\]]?\\s*\\**[.!]?\\s*$"
        ),
        ANSWER_LIST=re.compile(
            f"(?i:\\b(?:the\\s+)?(?:final\\s+|correct\\s+)?answer\\s*(?:is\\s*)?[:：]?\\s*)\\**\\s*[\\(\\[]?([{up}])[\\)\\]]?\\s*\\**\\s*(?:[,/]|(?i:\\band\\b|\\bor\\b))\\s*\\**\\s*[\\(\\[]?([{up}])(?![A-Za-z])"
        ),
        VERBOSE=re.compile(f"(?i:(?:correct\\s+)?answer\\s+is\\s+)\\**([{up}])(?![A-Za-z])\\**"),
    )


def letter_range(options):
    letters = [k for k in options if len(k) == 1 and k in LETTERS]
    return max(letters + ["D"])


BOXED = re.compile(
    "\\\\boxed\\{\\s*(?:\\\\text(?:bf)?\\{\\s*)?[\\(\\[]?([A-Z])[\\)\\]]?(?=\\s*[.:)}])"
)
REJECT_TO_ANSWER = (
    "Sorry, I can't help with images of people yet.",
    "I can't process this file.",
    "I'm sorry, but without the image provided",
    "Cannot determine the answer",
)


def unanswered(letter, method) -> bool:
    return letter == NO_ANSWER and method.endswith(
        ("fallback_no_marker", "fallback_conflicting_markers")
    )


def boxed_answer(text, valid):
    found = {m.group(1) for m in BOXED.finditer(text)}
    if len(found) == 1:
        letter = next(iter(found))
        if letter in valid:
            return letter
    return None


def _count_choice(splits, choices):
    return sum((1 for c in choices if c in splits))


def _can_infer_option(answer: str, choices, patterns):
    if "Failed to obtain answer via API" in answer:
        return False
    for err in REJECT_TO_ANSWER:
        if err in answer:
            return NO_ANSWER
    answer_mod = copy.copy(answer)
    for ch in ".()[],:;!*#{}":
        answer_mod = answer_mod.replace(ch, " ")
    splits = [x.strip() for x in answer_mod.split()]
    count = _count_choice(splits, choices)
    if count == 1:
        for ch in choices:
            if ch in splits and splits.index(ch) > len(splits) - 5:
                return ch
    elif count == 0 and _count_choice(splits, {NO_ANSWER, ""}) == 1:
        return NO_ANSWER
    match = patterns.VERBOSE.search(answer or "")
    if match and match.group(1).upper() in choices:
        return match.group(1).upper()
    return False


def _can_infer_text(answer: str, choices):
    answer = answer.lower()
    if len(answer) > 2 * sum((len(str(v)) for v in choices.values())):
        return False
    matched = [k for k, v in choices.items() if str(v).lower() in answer]
    return matched[0] if len(matched) == 1 else False


def _can_infer(answer, choices, patterns):
    return _can_infer_option(str(answer), choices, patterns) or _can_infer_text(
        str(answer), choices
    )


def _head(response, options, patterns):
    match = patterns.LEADING.match(response)
    if match:
        letter = next((group for group in match.groups() if group))
        if letter in options:
            return letter
    match = patterns.EXPLICIT_HEAD.match(response)
    if match and match.group(1) in options:
        return match.group(1)
    return _can_infer(response, dict(options), patterns) or NO_ANSWER


def parse(response, options) -> tuple[str, str]:
    if not isinstance(response, str):
        raise TypeError("MCQ response must be text")
    last = letter_range(options)
    patterns = _patterns(last)
    valid = {k: v for k, v in options.items() if len(k) == 1 and "A" <= k <= last}
    text, prefix = (response, "")
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[-1].strip()
        prefix = "after_think_close_"
        if not text:
            return (NO_ANSWER, prefix + "empty_answer")
    for pattern, method in (
        (patterns.WHOLE_LETTER, "whole_response_letter"),
        (patterns.WHOLE_EXPLICIT, "whole_response_explicit_answer"),
    ):
        match = pattern.fullmatch(text)
        if match and match.group(1).upper() in valid:
            return (match.group(1).upper(), prefix + method)
    boxed = boxed_answer(text, valid)
    if boxed:
        return (boxed, prefix + "boxed_final_answer")
    if any(
        (m.group(1) in valid and m.group(2) in valid for m in patterns.ANSWER_LIST.finditer(text))
    ):
        return (NO_ANSWER, prefix + "ambiguous_answer_list")
    explicit = [m for m in patterns.PATTERNS[1].finditer(text) if m.group(1) in valid]
    answers = {m.group(1) for m in explicit}
    if len(answers) > 1:
        final = patterns.CONCLUSION.search(text)
        if len(explicit) == 2 and final and (final.group(1) in valid):
            return (final.group(1), prefix + "explicit_concluding_answer")
        return (NO_ANSWER, prefix + "ambiguous_explicit_answers")
    if len(answers) == 1:
        return (next(iter(answers)), prefix + "unique_explicit_answer_phrase")
    candidates = {
        g.upper()
        for pattern in patterns.PATTERNS
        for m in pattern.finditer(text)
        for g in m.groups()
        if g and g.upper() in valid
    }
    if len(candidates) == 1:
        return (next(iter(candidates)), prefix + "unique_explicit_marker")
    return (
        _head(text, valid, patterns),
        prefix + ("fallback_no_marker" if not candidates else "fallback_conflicting_markers"),
    )
