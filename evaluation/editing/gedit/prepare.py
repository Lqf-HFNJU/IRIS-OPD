"""Read the official GEdit Arrow files and extract the selected language."""

import argparse
import io
import os
from pathlib import Path

from evaluation.io import write_jsonl


def prepare(source, output, language="en", seed=42, limit=None):
    import pyarrow.ipc as ipc
    from PIL import Image

    source, output = Path(source).resolve(), Path(output).resolve()
    shards = sorted(source.glob("data-*.arrow"))
    if not shards:
        raise FileNotFoundError(f"No GEdit Arrow shards in {source}")
    rows = []
    for shard in shards:
        with shard.open("rb") as stream:
            for batch in ipc.open_stream(stream):
                for item in batch.to_pylist():
                    lang = item["instruction_language"]
                    if lang != language:
                        continue
                    task, key = item["task_type"], item["key"]
                    identifier = f"{task}/{lang}/{key}"
                    destination = output.parent / "images" / task / lang / f"{key}.png"
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    stored = item["input_image"]
                    image_source = io.BytesIO(stored["bytes"]) if stored.get("bytes") else source / stored["path"]
                    with Image.open(image_source) as image:
                        image.save(destination)
                    rows.append({
                        "id": identifier,
                        "prompt": item["instruction"],
                        "source": os.path.relpath(destination, output.parent),
                        "outputs": [identifier.replace("/", "__") + ".png"],
                        "seeds": [seed + len(rows)],
                        "meta": {"task_type": task, "language": lang},
                    })
                    if limit is not None and len(rows) >= limit:
                        write_jsonl(output, rows)
                        return rows
    if not rows:
        raise ValueError(f"No GEdit records for language {language!r}")
    write_jsonl(output, rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("evaluation/data/gedit/raw"))
    parser.add_argument("--out", type=Path, default=Path("evaluation/data/gedit/records.jsonl"))
    parser.add_argument("--language", choices=("en", "cn"), default="en")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.seed < 0 or (args.limit is not None and args.limit < 1):
        parser.error("--seed must be nonnegative and --limit must be positive")
    rows = prepare(args.source, args.out, args.language, args.seed, args.limit)
    print(f"{len(rows)} records: {args.out}")


if __name__ == "__main__":
    main()
