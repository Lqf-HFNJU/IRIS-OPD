"""Read prepared task JSONL files in their stored order."""

from __future__ import annotations

import json
from pathlib import Path

TASK_NAMES = {"U": "understanding", "G": "generation", "E": "editing"}


class JsonlDataset:
    """One task per file; image paths are relative to that file."""

    def __init__(self, path, task, *, require_targets=False, validate_images=True):
        self.path = Path(path).resolve()
        if task not in TASK_NAMES:
            raise ValueError(f"Unknown task: {task}")
        self.task, self.records = task, []
        self.validate_images = validate_images
        self._image_paths, self._image_parents = {}, {}
        identifiers = set()
        with self.path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                    row = self._record(item, len(self.records), require_targets)
                    if row["record_id"] in identifiers:
                        raise ValueError(f"Duplicate id: {row['record_id']}")
                    identifiers.add(row["record_id"])
                    self.records.append(row)
                except (ValueError, TypeError, KeyError) as error:
                    raise ValueError(f"{self.path}:{line_number}: {error}") from error
        if not self.records:
            raise ValueError(f"Empty dataset: {self.path}")

    def _image(self, value):
        if not isinstance(value, str) or not value:
            raise ValueError("Image references must be nonempty path strings")
        path = self._image_paths.get(value)
        if path is None:
            path = Path(value).expanduser()
            if not path.is_absolute():
                path = self.path.parent / path
            parent_key = str(path.parent)
            parent = self._image_parents.get(parent_key)
            if parent is None:
                parent = path.parent.resolve()
                self._image_parents[parent_key] = parent
            path = parent / path.name
            if path.name == ".." or (self.validate_images and path.is_symlink()):
                path = path.resolve()
        if self.validate_images and not path.is_file():
            raise ValueError(f"Image does not exist: {path}")
        self._image_paths[value] = path
        return str(path)

    def _record(self, item, index, require_targets):
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("prompt"), str)
            or not item["prompt"].strip()
        ):
            raise ValueError("Each record must contain a nonempty string prompt")
        images = item.get("images", [])
        if not isinstance(images, list):
            raise ValueError("images must be a list of paths")
        if self.task in {"U", "E"} and len(images) != 1:
            raise ValueError(f"{self.task} training requires exactly one input image")
        if self.task == "G" and images:
            raise ValueError("Text-to-image generation has no input images")
        answer, target = item.get("answer"), item.get("target")
        if answer is not None and (not isinstance(answer, str) or not answer.strip()):
            raise ValueError("answer must be a nonempty string when provided")
        if require_targets and self.task == "U" and not answer:
            raise ValueError("SFT and target-state KD require answer for understanding")
        if require_targets and self.task in {"G", "E"} and not target:
            raise ValueError("SFT and target-state KD require target for image tasks")
        row = {
            "record_id": str(item.get("id", f"{self.task.lower()}_{index:07d}")),
            "task": self.task,
            "prompt": item["prompt"],
            "input_image_refs": [self._image(path) for path in images],
            "reference_image_refs": [self._image(target)] if target else [],
            "reference_text": answer or "",
            "split": "train",
        }
        for key in ("height", "width", "max_new_tokens"):
            if key in item:
                if type(item[key]) is not int or item[key] <= 0:
                    raise ValueError(f"{key} must be a positive integer")
                row[key] = item[key]
        if ("height" in row) != ("width" in row):
            raise ValueError("Set height and width together")
        if "height" in row and any(
            side % 16 or not 16 <= side <= 1024 for side in (row["height"], row["width"])
        ):
            raise ValueError("BAGEL height and width must be multiples of 16 between 16 and 1024")
        if "seeds" in item:
            seeds = item["seeds"]
            if (
                not isinstance(seeds, dict)
                or set(seeds) != {"rollout", "query", "supervision"}
                or any(type(value) is not int or not 0 <= value < 2**64 for value in seeds.values())
            ):
                raise ValueError(
                    "seeds must contain rollout, query and supervision integers in [0, 2**64)"
                )
            row["seeds"] = dict(seeds)
        return row

    def __len__(self):
        return len(self.records)

    def batch(self, step, global_batch_size, rank=0, world_size=1):
        """Shard a consecutive batch across ranks; wrap at the end of the file."""
        if global_batch_size < world_size or global_batch_size % world_size:
            raise ValueError("Each task's global batch size must be divisible by world size")
        start = step * global_batch_size
        return [
            self.records[(start + position) % len(self)]
            for position in range(rank, global_batch_size, world_size)
        ]
