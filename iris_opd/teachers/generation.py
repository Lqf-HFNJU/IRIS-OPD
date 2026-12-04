"""Frozen Z-Image velocity targets at the student's current image state."""
from __future__ import annotations

import torch
from .coordinates import validate_state, bagel_to_zimage, zimage_to_bagel


class GenerationTeacher:
    def __init__(self, model_dir, *, device="cuda:0"):
        from diffusers import ZImagePipeline
        self.device = torch.device(device)
        self.pipe = ZImagePipeline.from_pretrained(
            str(model_dir), local_files_only=True, torch_dtype=torch.bfloat16,
            vae=None).to(self.device)
        if self.pipe.vae is not None:
            raise ValueError("A same-state generation query must not load a VAE")
        for model in (self.pipe.transformer, self.pipe.text_encoder):
            model.eval().requires_grad_(False)
        self.pipe.set_progress_bar_config(disable=True)

    @torch.inference_mode()
    def __call__(self, request):
        state, sigma, (height, width) = validate_state(
            request["state"], request["sigma"], request["image_shape"])
        condition, pipe = request["condition"], self.pipe
        if condition.get("input_image_refs"):
            raise ValueError("Generation accepts a text condition without source images")
        prompt = condition["prompt"]
        for text in (prompt, ""):
            native = pipe.tokenizer.apply_chat_template(
                [{"role": "user", "content": text}], tokenize=False,
                add_generation_prompt=True, enable_thinking=True)
            if len(pipe.tokenizer(native, truncation=False)["input_ids"]) > 512:
                raise ValueError("Generation prompt exceeds the teacher's 512-token limit")
        positive, negative = pipe.encode_prompt(
            [prompt], device=self.device, negative_prompt=[""],
            do_classifier_free_guidance=True, max_sequence_length=512)
        patch_height, patch_width = height // 16, width // 16
        x = bagel_to_zimage(state, patch_height, patch_width).to(
            device=self.device, dtype=pipe.transformer.dtype)
        native_time = (1000 - torch.tensor([sigma], device=self.device,
                                         dtype=torch.float32) * 1000) / 1000
        raw = pipe.transformer([x, x], native_time.repeat(2),
                               [positive[0], negative[0]], return_dict=False)[0]
        if len(raw) != 2:
            raise ValueError("Expected the teacher's positive/negative velocity pair")
        field = raw[0].float() + 4.0 * (raw[0].float() - raw[1].float())
        velocity = zimage_to_bagel(-field, patch_height, patch_width).cpu()
        if not bool(torch.isfinite(velocity).all()):
            raise FloatingPointError("Generation teacher returned non-finite velocities")
        return {"velocity": velocity}
