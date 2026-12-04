# Evaluation protocol references: https://github.com/ZrrSkywalker/MathVerse/blob/main/evaluation/extract_answer_s1.py
# https://github.com/ZrrSkywalker/MathVerse/blob/main/evaluation/score_answer_s2.py
# Thanks to the MathVerse authors for their contributions.
"""MathVerse two-stage answer extraction and judging.

Run with --predictions predictions.jsonl --data /path/to/benchmark --out scores.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from evaluation.io import load_predictions, read_jsonl, records_path, write_metrics
from evaluation.judge import completion_text, make_client

from .prompts import build_extract_prompt, build_score_prompt

COUNT = 3940
JUDGEMENT_RETRIES = 5
TERMINAL_JUDGEMENT = re.compile(
    "(?:^|\\n)[^\\n]*\\bJudgement\\**\\s*(?::|\\bis\\b)\\s*\\**\\s*([01])\\s*\\**\\s*\\.?\\s*$",
    re.I,
)


def load_records(data_dir):
    records = {}
    for row in read_jsonl(records_path(data_dir)):
        gold = row["gold"]
        records[str(row["id"])] = {
            "question": gold["question_for_eval"],
            "answer": gold["answer"],
            "problem_version": gold["problem_version"],
        }
    return records


def score(predictions, records, client, model="gpt-4o", workers=16):

    def request(prompt):
        return {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": 256,
            "n": 1,
        }

    def one(rid):
        record = records[rid]
        response = (predictions.get(rid) or {}).get("response", "")
        if not response.strip():
            return {"id": rid, "score": 0.0, "method": "empty_response"}
        try:
            extraction_response = completion_text(
                client.chat.completions.create(**request(build_extract_prompt(response)))
            )
            extracted = extraction_response.replace("Extracted Answer: ", "").strip()
            if not extracted:
                return {"id": rid, "status": "failed", "error": "empty extraction"}
            inst = {
                "question": record["question"],
                "answer": record["answer"],
                "extraction": extracted,
            }
            payload = request(build_score_prompt(inst))
            text = completion_text(client.chat.completions.create(**payload))
            judgement_responses = [text]
            retries, terminal_used = (0, False)
            while (
                text.replace("Judgement:", "").strip() not in ("0", "1")
                and retries < JUDGEMENT_RETRIES
            ):
                retries += 1
                text = completion_text(client.chat.completions.create(**payload))
                judgement_responses.append(text)
            verdict = text.replace("Judgement:", "").strip()
            if verdict not in ("0", "1"):
                terminal = TERMINAL_JUDGEMENT.search(text)
                if terminal:
                    verdict, terminal_used = (terminal.group(1), True)
            if verdict not in ("0", "1"):
                return {"id": rid, "status": "failed", "error": "unparseable judgement"}
            row = {
                "id": rid,
                "score": float(verdict),
                "parsed": extracted,
                "judgement": verdict,
                "method": "official_two_stage",
                "extraction_response": extraction_response,
                "judgement_responses": judgement_responses,
            }
            if retries:
                row["judgement_retries"] = retries
            if terminal_used:
                row["judgement_from_terminal_statement"] = True
            return row
        except Exception as error:
            return {"id": rid, "status": "failed", "error": f"{type(error).__name__}: {error}"}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        details = list(pool.map(one, list(records)))
    failed = [row["id"] for row in details if row.get("status") == "failed"]
    if failed:
        raise SystemExit(
            f"MathVerse: {len(failed)} judge results unusable (e.g. {failed[:3]}). These are missing information, not zeros -- rerun those records live."
        )
    groups = defaultdict(list)
    for row in details:
        groups[records[row["id"]]["problem_version"]].append(row["score"])
    metrics = {
        "accuracy": 100.0 * sum((r["score"] for r in details)) / len(details),
        "count": len(details),
        "judge_model": model,
        "by_version": {
            k: {"count": len(v), "accuracy": 100.0 * sum(v) / len(v)}
            for k, v in sorted(groups.items())
        },
    }
    retried = sum((1 for row in details if row.get("judgement_retries")))
    if retried:
        metrics["judgement_retried"] = retried
    terminal = sum((1 for row in details if row.get("judgement_from_terminal_statement")))
    if terminal:
        metrics["judgement_from_terminal_statement"] = terminal
    return (metrics, details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--data", required=True, help="Benchmark JSONL file or directory")
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default="gpt-4o")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--api-key")
    parser.add_argument("--api-base")
    parser.add_argument("--allow-subset", action="store_true",
                        help="Score only the supplied records and label the result as a subset")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    records = load_records(args.data)
    if not records:
        parser.error("The data file contains no records")
    predictions = load_predictions(args.predictions, expected=len(records) if args.allow_subset else COUNT)
    if set(predictions) != set(records):
        raise ValueError("Prediction IDs must exactly match the benchmark records")
    with make_client(api_key=args.api_key, base_url=args.api_base) as client:
        metrics, details = score(
            predictions, records, client, model=args.model, workers=args.workers
        )
    metrics["evaluation_scope"] = "subset" if args.allow_subset else "full"
    metrics["benchmark_size"] = COUNT
    write_metrics(args.out, metrics, details)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
