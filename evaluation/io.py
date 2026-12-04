"""Read benchmark records and write predictions and scores."""

import json
from pathlib import Path


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"{path}:{number}: {error}") from error


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_predictions(path, expected=None):
    predictions = {}
    for row in read_jsonl(path):
        identifier = str(row["record_id"])
        if identifier in predictions:
            raise ValueError(f"Duplicate prediction: {identifier}")
        predictions[identifier] = row
    if expected is not None and len(predictions) != expected:
        raise ValueError(f"{path}: expected {expected} predictions, found {len(predictions)}")
    return predictions


def load_results(path, key="id"):
    rows = list(read_jsonl(path))
    identifiers = [str(row[key]) for row in rows]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError(f"{path}: duplicate {key} in results")
    return rows


def write_metrics(out_dir, metrics, per_sample=None):
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "metrics.json"
    path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if per_sample is not None:
        write_jsonl(output / "per_sample.jsonl", per_sample)
    return path


def records_path(data):
    path = Path(data)
    return path / "records.jsonl" if path.is_dir() else path


def resolve_asset(data, reference):
    path = Path(reference)
    if not path.is_absolute():
        path = records_path(data).parent / path
    if not path.is_file():
        raise FileNotFoundError(path)
    return path
