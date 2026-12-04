"""Download the fixed WISE-Verified annotations and its evaluation protocol."""

import argparse
import json
from pathlib import Path
import re
from urllib.request import urlopen

REVISION = "09b5539d64681bf11102fc5c87e63a387beaf71d"
BASE = f"https://raw.githubusercontent.com/PKU-YuanGroup/WISE/{REVISION}"
ANNOTATIONS = (
    "cultural_common_sense_verified.json",
    "spatio-temporal_reasoning_verified.json",
    "natural_science_verified.json",
)


def extract_protocol(source):
    match = re.search(r'"text":\s*f"""(.*?)"""', source, flags=re.DOTALL)
    if not match:
        raise ValueError("The source does not contain the WISE evaluation protocol")
    text = match.group(1)
    for key, field in [("Prompt", "prompt"), ("Explanation", "explanation")]:
        placeholder = "{prompt_data['" + key + "']}"
        if text.count(placeholder) != 1:
            raise ValueError(f"Unexpected protocol placeholder: {key}")
        text = text.replace(placeholder, "{" + field + "}")
    text.format(prompt="example", explanation="example")
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("evaluation/data/wise"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for filename in ANNOTATIONS:
        with urlopen(f"{BASE}/data_verified/{filename}", timeout=60) as response:
            content = response.read()
        rows = json.loads(content)
        if not rows or not all("prompt_id" in row and "Explanation" in row for row in rows):
            raise ValueError(f"Invalid WISE annotations: {filename}")
        (args.out / filename).write_bytes(content)
    # Read the protocol as data; no upstream Python is saved, imported or executed.
    with urlopen(f"{BASE}/vllm_eval.py", timeout=60) as response:
        protocol = extract_protocol(response.read().decode("utf-8"))
    (args.out / "protocol.txt").write_text(protocol, encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
