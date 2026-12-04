# Question schema and dependency protocol reference: https://github.com/TencentQQGYLab/ELLA/blob/main/dpg_bench/compute_dpg_bench.py
# Thanks to the ELLA/DPG-Bench authors for their contributions.
"""DPG questions and dependency graph."""

import csv
from pathlib import Path

MAPS = ("qid2tuple", "qid2dependency", "qid2question")


def load_questions(csv_path: Path) -> dict:
    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        needed = {"item_id", "proposition_id", "dependency", "tuple", "question_natural_language"}
        if (
            not reader.fieldnames
            or not needed.issubset(reader.fieldnames)
            or len(reader.fieldnames) != len(set(reader.fieldnames))
        ):
            raise SystemExit("DPG CSV has missing or duplicate columns")
        questions: dict = {}
        previous = None
        for number, row in enumerate(reader, 2):
            if None in row or any((row.get(field) is None for field in needed)):
                raise SystemExit(f"malformed DPG CSV row {number}")
            identity = row["item_id"]
            if not identity or not row["tuple"] or (not row["question_natural_language"]):
                raise SystemExit(f"empty DPG CSV field at row {number}")
            if identity != previous and identity in questions:
                raise SystemExit(f"noncontiguous DPG item: {identity}")
            qid = int(row["proposition_id"])
            item = questions.setdefault(identity, {name: {} for name in MAPS})
            if qid <= 0 or qid in item["qid2question"]:
                raise SystemExit(f"invalid or duplicate DPG qid: {identity}/{qid}")
            item["qid2tuple"][qid] = row["tuple"]
            item["qid2dependency"][qid] = [int(v.strip()) for v in row["dependency"].split(",")]
            item["qid2question"][qid] = row["question_natural_language"]
            previous = identity
    if not questions:
        raise SystemExit("DPG CSV is empty")
    for identity, item in questions.items():
        for qid, parents in item["qid2dependency"].items():
            if not parents or any(
                (p < 0 or (p != 0 and p not in item["qid2question"]) for p in parents)
            ):
                raise SystemExit(f"unresolved DPG dependency: {identity}/{qid}")
    return questions
