# Metric protocol reference: https://github.com/ByteDance-Seed/Bagel/tree/main/eval/gen/imgedit
# Thanks to the BAGEL and ImgEdit authors for their contributions.
# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

"""ImgEdit macro average over edit types."""


def score(rows):
    ok = [r for r in rows if r.get("status") == "ok"]
    types = {}
    for row in ok:
        types.setdefault(row["edit_type"], []).append(row["score"])
    by_type = {t: sum(v) / len(v) for t, v in sorted(types.items())}
    details = [
        {
            "id": r["id"],
            "status": r.get("status"),
            "score": r.get("score"),
            "edit_type": r.get("edit_type"),
        }
        for r in rows
    ]
    return (
        {
            "overall": sum(by_type.values()) / len(by_type) if by_type else None,
            "per_item_mean": sum((r["score"] for r in ok)) / len(ok) if ok else None,
            "by_type": by_type,
            "scored": len(ok),
            "count": len(rows),
            "unusable": sorted((r["id"] for r in rows if r.get("status") != "ok")),
            "retried": sum((1 for r in ok if r.get("retries"))),
        },
        details,
    )
