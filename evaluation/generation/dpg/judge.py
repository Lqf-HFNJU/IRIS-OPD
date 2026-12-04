# Reference: https://github.com/TencentQQGYLab/ELLA/blob/main/dpg_bench/compute_dpg_bench.py
# Thanks to the ELLA/DPG-Bench authors for their contributions.
# mPLUG inference and preprocessing adapted from https://github.com/modelscope/modelscope
# Copyright (c) Alibaba, Inc. and its affiliates. Licensed under Apache-2.0.
"""mPLUG VQA and dependency-aware DPG prompt scoring."""

from pathlib import Path


class Judge:
    def __init__(self, model_path, device="cuda:0"):
        from PIL import Image
        from torchvision import transforms
        from transformers import BertTokenizer
        from modelscope.models.multi_modal.mplug import CONFIG_NAME, MPlugConfig
        from modelscope.models.multi_modal.mplug_for_all_tasks import MPlugForAllTasks
        from modelscope.utils.device import create_device

        model_path = str(model_path)
        config = MPlugConfig.from_yaml_file(str(Path(model_path) / CONFIG_NAME))
        self.device_name = device
        self.device = create_device(device)
        self.tokenizer = BertTokenizer.from_pretrained(model_path)
        self.transform = transforms.Compose([
            transforms.Resize((config.image_res, config.image_res), interpolation=Image.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.48145466, 0.4578275, 0.40821073),
                std=(0.26862954, 0.26130258, 0.27577711),
            ),
        ])
        self.model = MPlugForAllTasks(model_path, device=device).eval().to(self.device)

    def _prepare(self, image, question):
        import torch

        image = self.transform(image.convert("RGB"))
        question = self.tokenizer(
            question.lower(), padding="max_length", truncation=True,
            max_length=25, return_tensors="pt",
        )
        return {
            "image": torch.stack([image], dim=0).to(self.device),
            "question": question.to(self.device),
        }

    def __call__(self, image, question):
        import torch
        from modelscope.utils.device import device_placement

        inputs = self._prepare(image, question)
        with device_placement("pytorch", self.device_name), torch.no_grad():
            return self.model(inputs)["text"]


def score_images(images, questions, judge):
    from PIL import Image

    image_scores, answers = [], []
    for index, image_path in enumerate(images):
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        values = {}
        for qid, question in questions["qid2question"].items():
            answer = judge(image, question)
            answers.append({"image": index, "question": question, "answer": answer})
            values[qid] = float(answer == "yes")
        # Preserve the benchmark's ordered propagation through the dependency graph.
        raw = dict(values)
        for qid, parents in questions["qid2dependency"].items():
            if any(parent != 0 and values[parent] == 0 for parent in parents):
                values[qid] = 0
        image_scores.append(sum(values.values()) / len(values))
    return {
        "score": sum(image_scores) / len(image_scores),
        "image_scores": image_scores,
        "answers": answers,
        "category_tuples": questions["qid2tuple"],
        "last_crop_category_scores": raw,
    }
