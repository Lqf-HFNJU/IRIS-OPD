"""Small file-format helpers for benchmark-specific preparation scripts."""

import argparse
import ast
import base64
import csv
import io
import json
import os
from pathlib import Path
import string
import sys

from PIL import Image


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--source", type=Path, required=True, help="Downloaded original data file or directory")
    parser.add_argument("--out", type=Path, required=True, help="Directory for records.jsonl and decoded images")
    parser.add_argument("--limit", type=int, help="Prepare the first N records for a small local run")
    return parser


def read_tsv(path):
    csv.field_size_limit(sys.maxsize)
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream, delimiter="\t")


def options(row):
    return {letter: str(row[letter]) for letter in string.ascii_uppercase
            if row.get(letter) not in (None, "", "nan")}


def listed(value):
    result = ast.literal_eval(value) if isinstance(value, str) and value.startswith("[") else value
    return result if isinstance(result, list) else [result]


def save_image(value, directory, name):
    directory = Path(directory)
    target = directory / "images"
    target.mkdir(parents=True, exist_ok=True)
    if isinstance(value, bytes):
        with Image.open(io.BytesIO(value)) as picture:
            suffix = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}.get(picture.format, ".img")
        path = target / (name + suffix)
        path.write_bytes(value)
    else:
        path = target / (name + ".png")
        value.save(path)
    return path.relative_to(directory).as_posix()


def tsv_images(row, directory, index, lookup=None, *, jpeg=False, jpeg_quality=75):
    payload = row["image"]
    visited = set()
    while lookup is not None and payload in lookup:
        if payload in visited:
            raise ValueError("Circular image reference in TSV")
        visited.add(payload)
        payload = lookup[payload]["image"]
    paths = []
    for position, value in enumerate(listed(payload)):
        data = base64.b64decode(value)
        if jpeg:
            # Retain the benchmark's decoded-image JPEG encoding.
            with Image.open(io.BytesIO(data)) as picture:
                if picture.mode not in ("1", "L", "I", "RGB"):
                    picture = picture.convert("RGB")
                output = io.BytesIO()
                picture.save(output, format="JPEG", quality=jpeg_quality)
                data = output.getvalue()
        paths.append(save_image(data, directory, f"{index:06d}_{position:02d}"))
    return paths


def image_messages(images, text):
    return ([{"type": "image", "ref": i} for i in range(len(images))]
            + [{"type": "text", "text": text}])


def mcq_prompt(row):
    text = f"Hint: {row['hint']}\n" if row.get("hint") not in (None, "", "nan") else ""
    text += f"Question: {row['question']}\nOptions:\n"
    text += "".join(f"{key}. {value}\n" for key, value in options(row).items())
    return text + "Please select the correct answer from the options above. \n"


def reference(path, directory):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return os.path.relpath(path, Path(directory).resolve())


def parquet_rows(directory, pattern):
    import pyarrow.parquet as pq
    paths = sorted(Path(directory).glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No files match {directory}/{pattern}")
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32):
            yield from batch.to_pylist()


def write_records(args, rows):
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    count, ids = 0, set()
    with (args.out / "records.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            identifier = str(row["id"])
            if identifier in ids:
                raise ValueError(f"Duplicate record ID: {identifier}")
            ids.add(identifier)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
            if args.limit is not None and count >= args.limit:
                break
    if not count:
        raise ValueError("No records found in the requested split")
    print(json.dumps({"records": count, "path": str(args.out / "records.jsonl")}))
