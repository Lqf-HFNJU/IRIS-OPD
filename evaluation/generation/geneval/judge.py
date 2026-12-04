# Evaluator and label references: https://github.com/ByteDance-Seed/Bagel/blob/main/eval/gen/geneval/evaluation/evaluate_images.py
# https://github.com/ByteDance-Seed/Bagel/blob/main/eval/gen/geneval/evaluation/object_names.txt
# Thanks to Dhruba Ghosh and the BAGEL authors for their contributions.
# Copyright (c) 2023 Dhruba Ghosh; (c) 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: MIT
"""Mask2Former detection and CLIP color classification for GenEval."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .criteria import COLORS, compute_iou, evaluate_requirements


class ImageCrops:
    def __init__(self, image, objects, transform, background="#999", crop=True):
        self.image = image.convert("RGB")
        self.blank = (
            self.image.copy()
            if background == "original"
            else Image.new("RGB", image.size, color=background)
        )
        self.objects, self.transform, self.crop = objects, transform, crop

    def __len__(self):
        return len(self.objects)

    def __getitem__(self, index):
        box, mask = self.objects[index]
        image = self.image
        if mask is not None:
            if tuple(image.size[::-1]) != tuple(mask.shape):
                raise ValueError("Detector mask and image geometry differ")
            image = Image.composite(image, self.blank, Image.fromarray(mask))
        if self.crop:
            image = image.crop(box[:4])
        return self.transform(image), 0


def detected_objects(
    result, names, tag, *, threshold=0.3, counting_threshold=0.9, max_objects=16, max_overlap=1.0
):
    boxes = result[0] if isinstance(result, tuple) else result
    masks = result[1] if isinstance(result, tuple) and len(result) > 1 else None
    confidence = counting_threshold if tag == "counting" else threshold
    detected = {}
    for index, name in enumerate(names):
        ordering = np.argsort(boxes[index][:, 4])[::-1]
        ordering = ordering[boxes[index][ordering, 4] > confidence][:max_objects].tolist()
        objects = []
        while ordering:
            chosen = ordering.pop(0)
            objects.append((boxes[index][chosen], None if masks is None else masks[index][chosen]))
            ordering = [
                other
                for other in ordering
                if max_overlap == 1
                or compute_iou(boxes[index][chosen], boxes[index][other]) < max_overlap
            ]
        if objects:
            detected[name] = objects
    return detected


class Judge:
    def __init__(
        self,
        checkpoint,
        config,
        device="cuda:0",
        clip_cache=None,
        *,
        threshold=0.3,
        counting_threshold=0.9,
        max_objects=16,
        max_overlap=1.0,
        position_threshold=0.1,
    ):
        from mmdet.apis import init_detector
        import open_clip

        self.detector = init_detector(str(config), str(checkpoint), device=device)
        self.clip, _, self.transform = open_clip.create_model_and_transforms(
            "ViT-L-14", pretrained="openai", device=device, cache_dir=clip_cache
        )
        self.tokenizer = open_clip.get_tokenizer("ViT-L-14")
        self.device, self.classifiers = device, {}
        self.names = Path(__file__).with_name("object_names.txt").read_text().splitlines()
        self.options = dict(
            threshold=threshold,
            counting_threshold=counting_threshold,
            max_objects=max_objects,
            max_overlap=max_overlap,
        )
        self.position_threshold = position_threshold

    def classify_color(self, image, objects, name):
        import torch
        from clip_benchmark.metrics import zeroshot_classification as zsc

        if name not in self.classifiers:
            self.classifiers[name] = zsc.zero_shot_classifier(
                self.clip,
                self.tokenizer,
                COLORS,
                [
                    f"a photo of a {{c}} {name}",
                    f"a photo of a {{c}}-colored {name}",
                    "a photo of a {c} object",
                ],
                self.device,
            )
        crops = ImageCrops(image, objects, self.transform)
        batches = torch.utils.data.DataLoader(crops, batch_size=16, num_workers=4)
        with torch.no_grad():
            predictions, _ = zsc.run_classification(
                self.clip, self.classifiers[name], batches, self.device
            )
        return [COLORS[index.item()] for index in predictions.argmax(1)]

    def __call__(self, image_path, metadata):
        from mmdet.apis import inference_detector

        result = inference_detector(self.detector, str(image_path))
        objects = detected_objects(result, self.names, metadata["tag"], **self.options)
        with Image.open(image_path) as source:
            image = ImageOps.exif_transpose(source)
            correct, reason = evaluate_requirements(
                image, objects, metadata, self.classify_color, self.position_threshold
            )
        return {
            "filename": str(image_path),
            "tag": metadata["tag"],
            "prompt": metadata["prompt"],
            "correct": correct,
            "reason": reason,
            "metadata": json.dumps(metadata),
            "details": json.dumps(
                {key: [box.tolist() for box, _ in value] for key, value in objects.items()}
            ),
        }
