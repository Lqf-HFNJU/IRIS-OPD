# Judging protocol and rubric references: https://github.com/ByteDance-Seed/Bagel/blob/main/eval/gen/imgedit/basic_bench.py
# https://github.com/PKU-YuanGroup/ImgEdit/blob/main/Benchmark/Basic/prompts.json
# Thanks to the BAGEL and ImgEdit authors for their contributions.
# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

"""ImgEdit rubric parsing and direct judge calls."""
import base64
import re
from collections import defaultdict
from pathlib import Path


def _label(value):
    value = re.sub("\\s+", " ", value.strip()).casefold()
    return re.sub("\\s*/\\s*", "/", value)


def _dimensions(rubric):
    if isinstance(rubric, str):
        if rubric.count("Example Response Format:") != 1:
            raise ValueError("rubric_missing_unique_example")
        body, example = rubric.split("Example Response Format:")
        short = re.findall("^([^\\n:]+): A number from 1 to 5\\.$", example, re.M)
        lines = body.splitlines()
        starts = [i for i, line in enumerate(lines) if re.match("^1\\s+", line)]
        if len(short) != 3 or len(starts) != 3:
            raise ValueError("rubric_requires_three_dimensions")
        dimensions = []
        for index, start in enumerate(starts):
            preceding = [line.strip() for line in lines[:start] if line.strip()]
            end = starts[index + 1] if index < 2 else len(lines)
            scale = [
                int(match[1])
                for line in lines[start:end]
                if (match := re.match("^([0-9]+)\\s+", line))
            ]
            if not preceding or scale != [1, 2, 3, 4, 5]:
                raise ValueError("rubric_scale_differs_from_integers_1_to_5")
            dimensions.append({"canonical": short[index], "aliases": [short[index], preceding[-1]]})
    else:
        dimensions = rubric
    if not isinstance(dimensions, (list, tuple)) or len(dimensions) != 3:
        raise ValueError("rubric_requires_three_dimensions")
    normalized, owners = ([], {})
    for index, dimension in enumerate(dimensions):
        if not isinstance(dimension, dict):
            raise ValueError("rubric_dimension_not_mapping")
        aliases = dimension.get("aliases", dimension.get("labels"))
        if (
            not isinstance(aliases, (list, tuple))
            or not aliases
            or any((not isinstance(x, str) or not x.strip() for x in aliases))
        ):
            raise ValueError("rubric_aliases_missing")
        canonical = dimension.get("canonical", aliases[0])
        for alias in aliases:
            key = _label(alias)
            if key in owners and owners[key] != index:
                raise ValueError("rubric_alias_collision")
            owners[key] = index
        normalized.append({"canonical": canonical, "aliases": list(aliases)})
    return (normalized, owners)


def _format_line(raw):
    line = raw.strip()
    for _ in range(3):
        cleaned = re.sub("^(?:#{1,6}\\s+|[-*+•]\\s+|[0-9]+[.)]\\s+)", "", line)
        if cleaned == line:
            break
        line = cleaned
    for marker in ("*", "_"):
        escaped = re.escape(marker)
        pattern = (
            f"(?<!{escaped})({escaped}{{1,3}})(?!{escaped})(.+?)(?<!{escaped})\\1(?!{escaped})"
        )
        line = re.sub(pattern, "\\2", line)
    line = re.sub("`([^`\\n]+)`", "\\1", line)
    return line.strip()


def _score_value(tail):
    """Read an explicit integer verdict without accepting alternative scores."""
    match = re.fullmatch(r"([1-5])(?P<suffix>.*)", tail)
    if not match:
        raise ValueError("invalid_dimension_integer")
    suffix = match["suffix"]
    if suffix.startswith("/") or re.match(r"^\s+/", suffix):
        scale = re.match(r"^\s*/\s*5(?=$|\s|[.:(])", suffix)
        if not scale:
            raise ValueError("ambiguous_dimension_fraction")
        suffix = suffix[scale.end():]
    if suffix.strip() in ("", "."):
        return int(match[1])
    # Explanations need a visible boundary so decimals and ranges are not truncated.
    if not re.fullmatch(
        r"(?:\s+\([A-Za-z][^\n]*\)\.?|\s+[-–—]\s+[A-Za-z][^\n]*|[.:]\s+[A-Za-z][^\n]*)",
        suffix,
    ):
        raise ValueError("ambiguous_dimension_value_suffix")
    alternatives = re.search(
        r"\b(?:score|rating)\s*(?:(?:is|of|could be|should be)\s*|[:=]\s*)?"
        r"(?:[0-9]|one\b|two\b|three\b|four\b|five\b)|"
        r"\b(?:or|maybe|alternatively)\s+(?:[1-5]|one|two|three|four|five)\s*(?=[).;,]|$)",
        suffix,
        re.I,
    )
    if alternatives:
        raise ValueError("alternative_dimension_score")
    return int(match[1])


def parse_rubric(raw_text, rubric):
    result = {
        "valid": False,
        "score": None,
        "components": None,
        "reason": None,
        "matched_lines": [],
    }
    try:
        dimensions, aliases = _dimensions(rubric)
        if not isinstance(raw_text, str) or not raw_text.strip():
            raise ValueError("missing_response_text")
        lines = raw_text.splitlines()
        if (
            "```" in raw_text
            or "~~~" in raw_text
            or any(
                (
                    re.match("^\\s*>", line)
                    or re.match(
                        "^(?:Example|For example|Sample|Template|Quoted rubric)\\b",
                        _format_line(line),
                        re.I,
                    )
                    for line in lines
                )
            )
        ):
            raise ValueError("quoted_or_example_judgment")
        matches, consumed = (defaultdict(list), set())
        prose_labels = {
            "brief reasoning",
            "reasoning",
            "explanation",
            "analysis",
            "evaluation",
            "scores",
            "final scores",
        }
        for index, raw in enumerate(lines):
            if index in consumed:
                continue
            line = _format_line(raw)
            if ":" not in line:
                if re.fullmatch("[+\\-]?[0-9]+(?:\\.[0-9]+)?\\.?", line):
                    raise ValueError("unlabeled_numeric_score")
                continue
            heading, tail = line.split(":", 1)
            key, tail = (_label(heading), tail.strip())
            owner = aliases.get(key)
            if owner is None:
                if re.match("^[+\\-]?[0-9]|^N/A\\b", tail, re.I) and (
                    key not in prose_labels or re.fullmatch("[+\\-]?[0-9]+\\.?", tail)
                ):
                    raise ValueError("unexpected_score_field")
                continue
            value_line = index
            if not tail:
                at = index + 1
                if at < len(lines) and (not lines[at].strip()):
                    at += 1
                if at >= len(lines):
                    continue
                adjacent = _format_line(lines[at])
                if not re.match("^[+\\-]?[0-9]", adjacent):
                    continue
                tail, value_line = (adjacent, at)
                consumed.add(at)
            if re.match("^(?:N/A|none|not applicable|unrated|cannot score)\\b", tail, re.I):
                raise ValueError("abstained_dimension")
            if not re.match("^[+\\-]?[0-9]", tail):
                continue
            value = _score_value(tail)
            matches[owner].append(
                {
                    "line_number": index + 1,
                    "raw_line": raw,
                    "value_line_number": value_line + 1,
                    "canonical": dimensions[owner]["canonical"],
                    "score": value,
                }
            )
            if len(matches[owner]) != 1:
                raise ValueError("duplicate_numeric_dimension")
        if any((len(matches[index]) != 1 for index in range(3))):
            missing = [dimensions[index]["canonical"] for index in range(3) if not matches[index]]
            result["missing_dimensions"] = missing
            raise ValueError("missing_numeric_dimension")
        matched = [matches[index][0] for index in range(3)]
        values = [row["score"] for row in matched]
        result.update(
            valid=True,
            score=round(sum(values) / 3, 2),
            components=values,
            reason="complete_source_rubric",
            matched_lines=matched,
            normalized="\n".join((f"{row['canonical']}: {row['score']}" for row in matched)),
            prompt_order_constraint_violated=max(values[1:]) > values[0],
        )
    except (ValueError, TypeError) as exc:
        result["reason"] = str(exc)
    return result


def payload(model, rubric, instruction, source, edited):
    def image_part(path):
        # Preserve the benchmark's raw-byte encoding and fixed MIME label.
        encoded = base64.b64encode(Path(path).read_bytes()).decode("utf-8")
        return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}}

    return {
        "model": model,
        "stream": False,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": rubric.replace("<edit_prompt>", instruction)},
                    image_part(source),
                    image_part(edited),
                ],
            }
        ],
    }


def parse_scores(text, rubric):
    verdict = parse_rubric(text, rubric)
    if not verdict["valid"]:
        raise ValueError(verdict["reason"])
    return {"score": verdict["score"], "components": verdict["components"]}
