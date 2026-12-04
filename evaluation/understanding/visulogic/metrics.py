# Reference: https://github.com/VisuLogic-Benchmark/VisuLogic-Eval/blob/main/evaluation/eval_model.py
# Thanks to the VisuLogic authors for their contributions.
# SPDX-License-Identifier: Apache-2.0
"""Extract VisuLogic boxed and explicit option answers."""
import re

Option_list = ["A", "B", "C", "D"]


def extract_last_boxed_content(text):
    stack = []
    last_boxed_content = None
    text = str(text)
    if len(text) < 3:
        return text
    pattern = re.finditer("\\\\boxed\\{|[^\\\\]\\}", text)
    try:
        for match in pattern:
            if match.group().endswith("\\boxed{"):
                stack.append(match.end())
            elif match.group().endswith("}") and stack:
                start = stack.pop()
                if not stack:
                    last_boxed_content = text[start : match.start() + 1]
        if last_boxed_content:
            latex_commands = ["\\text{", "\\rm{", "\\mathbf{", "$"]
            for cmd in latex_commands:
                last_boxed_content = last_boxed_content.replace(cmd, "")
            last_boxed_content = last_boxed_content.replace("}", "")
            if (
                "LETTER".lower() in last_boxed_content.lower()
                or "or" in last_boxed_content
                or len(last_boxed_content) > 2
            ):
                last_boxed_content = text
    except Exception:
        last_boxed_content = text
    return "N" if last_boxed_content == None else last_boxed_content


def extract_lang_content(ans):
    ans = str(ans)
    ans = ans.replace("<|endoftext|>", "")
    for c in Option_list:
        if (
            ans.endswith(f" {c}.")
            or ans.endswith(f" ({c}).")
            or ans.startswith(f"{c}\n")
            or ans.startswith(f"({c})\n")
            or ans.startswith(f"({c}) {c}\n")
        ):
            return c
    lower_ans = ans.lower()
    for flag in [
        "answer:",
        "the final answer is:",
        "the answer is option:",
        "the answer is:",
        "the correct answer is option:",
        "the correct answer is:",
        "the answer should be:",
        "the final answer is",
        "the answer is option",
        "the answer is",
        "the correct answer is option",
        "the correct answer is",
        "the answer should be",
    ]:
        if flag in lower_ans:
            lower_ans = lower_ans.split(flag)[-1].strip()
            lower_ans = lower_ans.split("\n")[0].split(".")[0]
            upper_ans = lower_ans.upper()
            if upper_ans in Option_list:
                return upper_ans
    return ans
