# Adapted from: https://github.com/facebookresearch/GenEval2/blob/main/evaluation.py
# Thanks to the GenEval 2 authors for their contributions.
# Copyright: Meta Platforms, Inc. and affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0
"""One-token Qwen3-VL soft-TIFA judgments."""


def answer_variants(question, answer):
    if not question.startswith("How many"):
        return ["Yes", "yes", " yes", " Yes"]
    words = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
    number = str(words.index(answer) + 1) if answer in words else "other"
    return [
        answer,
        answer.capitalize(),
        " " + answer,
        " " + answer.capitalize(),
        number,
        " " + number,
    ]


class Judge:
    def __init__(self, model_path, device_map="auto"):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.processor = AutoProcessor.from_pretrained(
            model_path, torch_dtype="auto", device_map=device_map
        )
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path, dtype="auto", device_map=device_map
        ).eval()

    def __call__(self, image, vqa_list):
        import torch

        atoms = []
        with torch.no_grad():
            for question, answer in vqa_list:
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": str(image)},
                            {"type": "text", "text": question + " Answer in one word."},
                        ],
                    }
                ]
                inputs = self.processor.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                ).to(self.model.device)
                output = self.model.generate(
                    **inputs,
                    max_new_tokens=1,
                    do_sample=False,
                    output_scores=True,
                    return_dict_in_generate=True
                )
                probabilities = output.scores[0].softmax(dim=-1)
                value = 0
                for variant in answer_variants(question, answer):
                    token = self.processor.tokenizer.encode(variant)[0]
                    value += probabilities[0, token].item()
                atoms.append(value)
        return atoms
