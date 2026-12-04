# Reference: https://github.com/ByteDance-Seed/Bagel/blob/main/eval/gen/gedit/calculate_statistics.py
# Thanks to the BAGEL authors for their contributions.
# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

"""GEdit category means and semantic/quality geometric mean."""


def score(rows, by="group"):
    ok = [r for r in rows if r.get("status") == "ok"]
    groups = {}
    for row in ok:
        groups.setdefault(row[by], []).append(row)
    by_group = {
        g: {k: sum((r[k] for r in members)) / len(members) for k in ("SC", "PQ", "O")}
        | {"count": len(members)}
        for g, members in sorted(groups.items())
    }
    overall = (
        {k: sum((v[k] for v in by_group.values())) / len(by_group) for k in ("SC", "PQ", "O")}
        if by_group
        else {}
    )
    details = [
        {
            "id": r["id"],
            "status": r.get("status"),
            "SC": r.get("SC"),
            "PQ": r.get("PQ"),
            "O": r.get("O"),
            "group": r.get("group"),
        }
        for r in rows
    ]
    return (
        {
            "overall": overall.get("O"),
            "SC": overall.get("SC"),
            "PQ": overall.get("PQ"),
            "scored": len(ok),
            "count": len(rows),
            "unusable": sorted((r["id"] for r in rows if r.get("status") != "ok")),
            "retried": sum((1 for r in ok if r.get("retries"))),
            "by_group": by_group,
        },
        details,
    )
