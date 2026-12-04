#!/usr/bin/env python3
"""Download BAGEL and the frozen expert models from Hugging Face."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "student": "ByteDance-Seed/BAGEL-7B-MoT",
    "understanding_teacher": "Qwen/Qwen2.5-VL-72B-Instruct",
    "generation_teacher": "Tongyi-MAI/Z-Image",
    "editing_teacher": "black-forest-labs/FLUX.1-Kontext-dev",
}


def download_patterns(role):
    metadata = ["*.json", "*.txt", "*.model", "LICENSE*", "README.md"]
    if role == "student":
        weights = ["ema.safetensors", "ae.safetensors"]
    elif role == "understanding_teacher":
        weights = ["model*.safetensors"]
    else:
        weights = ["text_encoder*/*.safetensors", "transformer/*.safetensors", "vae/*.safetensors"]
    return metadata + weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=["student"])
    parser.add_argument("--root", type=Path, default=ROOT / "downloads/models")
    args = parser.parse_args()
    from huggingface_hub import snapshot_download

    for role in args.models:
        repo_id = MODELS[role]
        directory = args.root / repo_id
        snapshot_download(repo_id, local_dir=directory, allow_patterns=download_patterns(role))
        print(f"{role}: {directory}")


if __name__ == "__main__":
    main()
