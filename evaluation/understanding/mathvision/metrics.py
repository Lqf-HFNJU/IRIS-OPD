# References: https://github.com/mathllm/MATH-V/blob/main/evaluation/utils.py
# https://github.com/mathllm/MATH-V/blob/main/evaluation/evaluate.py
# Thanks to the MATH-V authors for their contributions.
# SPDX-License-Identifier: MIT
"""MathVision LaTeX normalization and two-decimal mathematical equivalence."""
import math
import re

from latex2sympy2 import latex2sympy

_MATH_NAMES = {name: getattr(math, name) for name in dir(math) if not name.startswith("_")}


def _number(expression):
    # Evaluate the parsed mathematical expression with the published math namespace.
    return eval(str(latex2sympy(expression)), {"__builtins__": {}}, _MATH_NAMES)


def is_number(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


def eval_tuple(s):
    sl = s[1:-1].split(",")
    try:
        if s[0] == "(" and s[-1] == ")" and (len(sl) > 1):
            s = ",".join(
                [
                    (
                        str(round(_number(sub), 2))
                        if "infty" not in sub and sub not in ["a", "-a"]
                        else sub
                    )
                    for sub in sl
                ]
            )
            return f"({s})"
        elif s[0] == "[" and s[-1] == "]" and (len(sl) > 1):
            s = ",".join(
                [
                    (
                        str(round(_number(sub), 2))
                        if "infty" not in sub and sub not in ["a", "-a"]
                        else sub
                    )
                    for sub in sl
                ]
            )
            return f"[{s}]"
    except Exception:
        return s
    return s


def is_equal(asw: str, gt_asw: str) -> bool:
    asw = asw.lower()
    gt_asw = gt_asw.lower()
    if asw.replace(" ", "") == "" or gt_asw.replace(" ", "") == "":
        return False
    if gt_asw.strip() == asw.strip():
        return True
    asw = eval_tuple(asw)
    gt_asw = eval_tuple(gt_asw)
    if gt_asw == asw:
        return True
    try:
        if round(_number(gt_asw), 2) == round(_number(asw), 2):
            return True
        else:
            return False
    except:
        return False


def _fix_fracs(string):
    substrs = string.split("\\frac")
    new_str = substrs[0]
    if len(substrs) > 1:
        substrs = substrs[1:]
        for substr in substrs:
            new_str += "\\frac"
            if len(substr) > 0 and substr[0] == "{":
                new_str += substr
            else:
                try:
                    assert len(substr) >= 2
                except:
                    return string
                a = substr[0]
                b = substr[1]
                if b != "{":
                    if len(substr) > 2:
                        post_substr = substr[2:]
                        new_str += "{" + a + "}{" + b + "}" + post_substr
                    else:
                        new_str += "{" + a + "}{" + b + "}"
                elif len(substr) > 2:
                    post_substr = substr[2:]
                    new_str += "{" + a + "}" + b + post_substr
                else:
                    new_str += "{" + a + "}" + b
    string = new_str
    return string


def _fix_a_slash_b(string):
    if len(string.split("/")) != 2:
        return string
    a, b = string.split("/")
    try:
        a = int(a)
        b = int(b)
        assert string == "{}/{}".format(a, b)
        new_string = "\\frac{" + str(a) + "}{" + str(b) + "}"
        return new_string
    except:
        return string


def _remove_right_units(string):
    splits = string.split("\\text{ ")
    return splits[0]


def _fix_sqrt(string):
    if "\\sqrt" not in string:
        return string
    splits = string.split("\\sqrt")
    new_string = splits[0]
    for split in splits[1:]:
        if len(split) > 0 and split[0] != "{":
            a = split[0]
            new_substr = "\\sqrt{" + a + "}" + split[1:]
        else:
            new_substr = "\\sqrt" + split
        new_string += new_substr
    return new_string


def _strip_string(string):
    string = string.replace("\n", "")
    string = string.replace("\\!", "")
    string = string.replace("\\\\", "\\")
    string = string.replace("tfrac", "frac")
    string = string.replace("dfrac", "frac")
    string = string.replace("\\left", "")
    string = string.replace("\\right", "")
    string = string.replace("^{\\circ}", "")
    string = string.replace("^\\circ", "")
    string = string.replace("\\$", "")
    string = string.replace("$", "")
    string = _remove_right_units(string)
    string = string.replace("\\%", "")
    string = string.replace("\\%", "")
    string = string.replace(" .", " 0.")
    string = string.replace("{.", "{0.")
    if len(string) == 0:
        return string
    if string[0] == ".":
        string = "0" + string
    if len(string.split("=")) == 2:
        string = string.split("=")[-1]
    if len(string.split("\\approx")) == 2:
        string = string.split("\\approx")[-1]
    if "sqrt" in string:
        string = _fix_sqrt(string)
    string = string.replace(" ", "")
    if "sqrt" in string:
        string = _fix_fracs(string)
    if string == "0.5":
        string = "\\frac{1}{2}"
    string = _fix_a_slash_b(string)
    return string


def find_math_answer(s: str) -> str:
    s = s.lower()
    if "{}" in s:
        s = s.replace("{}", "")
    try:
        pattern = re.compile("oxed{(.*)}", flags=re.S)
        ans = pattern.findall(s)[-1]
    except:
        ans = s
    if ans.find("}") != -1 and (ans.find("{") == -1 or ans.find("}") < ans.find("{")):
        ans = ans.split("}")[0]
    ans = ans.split("=")[-1]
    ans = ans.split("\\approx")[-1]
    ans = ans.replace(" ", "").replace("\\,", "").replace("∞", "\\infty")
    ans = ans.replace("+\\infty", "\\infty").replace("\\\\", "\\").replace("\n", "")
    ans = ans.replace("\\text", "").replace("\\mbox", "").replace("bmatrix", "pmatrix")
    ans = ans.replace("\\left", "").replace("\\right", "").replace("^{\\circ}", "")
    ans = ans.replace("^\\circ", "").replace("{m}^3", "").replace("m^3", "")
    ans = ans.replace("{units}", "").replace("units", "").replace("{km}", "").replace("km", "")
    return _strip_string(ans)


def evaluate_answer(response, answer, options):
    line = {"response": response}
    raw_exampe = {"answer": answer, "options": options}
    gt_answer = str(raw_exampe["answer"])
    if len(raw_exampe["options"]) > 0:
        gt_answer_value = raw_exampe["options"][ord(gt_answer) - ord("A")]
    else:
        gt_answer_value = ""
    model_answer = line["response"].strip()
    for c in "ABCDE":
        if (
            model_answer.endswith(f" {c}.")
            or model_answer.endswith(f" ({c}).")
            or model_answer.startswith(f"{c}\n")
            or model_answer.startswith(f"({c})\n")
            or model_answer.startswith(f"({c}) {c}\n")
        ):
            model_answer = c
    if is_number(model_answer.split("is ")[-1].rstrip(".")):
        model_answer = model_answer.split("is ")[-1].rstrip(".")
    if "oxed{" not in model_answer:
        for flag in [
            "the final answer is",
            "the answer is",
            "the correct answer is",
            "the answer should be",
        ]:
            raw_model_answer = model_answer
            model_answer = model_answer.split(flag)[-1].strip()
            if flag in raw_model_answer:
                model_answer = model_answer.split("\n")[0].split(". ")[0]
            flag = flag.replace("the", "The")
            raw_model_answer = model_answer
            model_answer = model_answer.split(flag)[-1].strip()
            if flag in raw_model_answer:
                model_answer = model_answer.split("\n")[0].split(". ")[0]
    elif model_answer.count("oxed{") > 1:
        model_answer = "\\boxed{" + model_answer.split("oxed{")[-1]
    model_answer = (
        find_math_answer(model_answer)
        .replace("(a)", "a")
        .replace("(b)", "b")
        .replace("(c)", "c")
        .replace("(d)", "d")
        .replace("(e)", "e")
        .replace("{a}", "a")
        .replace("{b}", "b")
        .replace("{c}", "c")
        .replace("{d}", "d")
        .replace("{e}", "e")
        .rstrip(".")
        .lstrip(":")
        .strip()
    )
    line["model_answer"] = model_answer
    line["correct"] = is_equal(gt_answer, model_answer) or is_equal(gt_answer_value, model_answer)
    return (line["model_answer"], bool(line["correct"]))
