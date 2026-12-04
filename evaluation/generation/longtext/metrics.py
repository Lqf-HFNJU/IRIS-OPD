# Reference: https://github.com/OpenSenseNova/SenseNova-U1/blob/main/evaluation/gen/longtext/eval_images_longtext.py
# Thanks to the SenseNova-U1 authors for their contributions.
"""Benchmark score aggregation."""

from collections import defaultdict


def score(rows):
    matched = sum((int(r["matched"]) for r in rows))
    total_gt = sum((int(r["total_gt"]) for r in rows))
    by_category = defaultdict(lambda: {"matched": 0, "total_gt": 0, "count": 0})
    for row in rows:
        bucket = by_category[str(row.get("category", ""))]
        bucket["matched"] += int(row["matched"])
        bucket["total_gt"] += int(row["total_gt"])
        bucket["count"] += 1
    for bucket in by_category.values():
        bucket["score"] = bucket["matched"] / bucket["total_gt"] if bucket["total_gt"] else 0.0
    details = [
        {
            "image": r.get("image"),
            "prompt_id": r.get("prompt_id"),
            "matched": int(r["matched"]),
            "total_gt": int(r["total_gt"]),
            "score": float(r["score"]),
        }
        for r in rows
    ]
    return (
        {
            "text_score": matched / total_gt if total_gt else 0.0,
            "images": len(rows),
            "matched": matched,
            "total_gt": total_gt,
            "by_category": dict(sorted(by_category.items())),
        },
        details,
    )


from collections import Counter
import re
from typing import Any


def preprocess_string(s: str, mode: str = "en") -> str:
    cleaned = re.sub(
        r"[^\u4e00-\u9fa5a-zA-Z0-9\sàâäéèêëîïôöùûüçÀÂÄÉÈÊËÎÏÔÖÙÛÜÇ]",
        "",
        s,
    )
    if mode == "en":
        return re.sub(r"\s+", " ", cleaned).strip().lower()
    pattern = re.compile(r"[\u4e00-\u9fa5a-zA-Z0-9àâäéèêëîïôöùûüçÀÂÄÉÈÊËÎÏÔÖÙÛÜÇ]")
    return "".join(pattern.findall(s)).strip()


def counter2list(counter: Counter) -> list[str]:
    return [item for item, count in counter.items() for _ in range(count)]


def calculate_match_count(text_gt: str, ocr_str: str, mode: str = "en") -> tuple[int, int]:
    if mode == "en":
        gt_tokens = text_gt.split()
        ocr_tokens = ocr_str.split()
        return len(counter2list(Counter(gt_tokens) & Counter(ocr_tokens))), len(gt_tokens)

    return len(counter2list(Counter(text_gt) & Counter(ocr_str))), len(text_gt)


def score_row(row: dict[str, Any], mode: str) -> dict[str, Any]:
    ocr_gt_raw = row["ocr_gt"]
    if isinstance(ocr_gt_raw, list):
        ocr_gt_raw = " ".join(str(x) for x in ocr_gt_raw)
    ocr_gt = preprocess_string(str(ocr_gt_raw), mode)
    ocr_results = preprocess_string(str(row.get("ocr_results", "")), mode)
    matched, total_gt = calculate_match_count(ocr_gt, ocr_results, mode)
    scored = dict(row)
    scored["ocr_gt"] = ocr_gt_raw
    scored["matched"] = matched
    scored["total_gt"] = total_gt
    scored["score"] = matched / total_gt if total_gt else 0.0
    return scored
