# Reference: https://github.com/OpenSenseNova/SenseNova-U1/blob/main/evaluation/gen/longtext/eval_images_longtext.py
# Thanks to the SenseNova-U1 authors for their contributions.
# Adapted from OpenSenseNova/SenseNova-U1, Apache-2.0.
"""Local Qwen2.5-VL OCR judge."""

PROMPT = (
    "Recognize the text in the image, only reply with the text content, "
    "but avoid repeating previously mentioned content. "
    "If no text is recognized, please reply with 'No text recognized'."
)


def clean_text(text):
    for keyword in ["addCriterion", "No text recognized."]:
        text = text.replace(keyword, "").replace("\n" + keyword, "").replace(keyword + "\n", "")
    return text


class Judge:
    def __init__(self, model_path, device="cuda:0"):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.device = device
        self.model = (
            Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_path, torch_dtype=torch.bfloat16, local_files_only=True
            )
            .to(device)
            .eval()
        )
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)

    def __call__(self, image):
        import torch
        from qwen_vl_utils import process_vision_info

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": str(image)},
                    {"type": "text", "text": PROMPT},
                ],
            }
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        images, _ = process_vision_info(messages)
        inputs = self.processor(text=text, images=images, padding=True, return_tensors="pt").to(
            self.device
        )
        with torch.no_grad():
            output = self.model.generate(**inputs, max_new_tokens=1024)
        tokens = [out[len(source) :] for source, out in zip(inputs.input_ids, output)]
        return clean_text(
            self.processor.batch_decode(
                tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]
        )
