"""Frozen FLUX.1-Kontext velocity targets with native source-image conditioning."""
from __future__ import annotations

from importlib import import_module
from pathlib import Path
import torch
from .coordinates import validate_state, bagel_to_flux, flux_to_bagel, PACKED_WIDTH


def require_native_t5_norm():
    """Require the CUDA Apex RMSNorm used by the teacher's T5 encoder."""
    message = ("The editing teacher requires NVIDIA Apex FusedRMSNorm with its CUDA "
               "extension. Install the teacher environment using scripts/install.sh.")
    try:
        native = import_module("apex.normalization").FusedRMSNorm
        import_module("fused_layer_norm_cuda")
        selected = import_module("transformers.models.t5.modeling_t5").T5LayerNorm
    except (ImportError, AttributeError, OSError, RuntimeError) as error:
        raise RuntimeError(message) from error
    if selected is not native:
        raise RuntimeError(message + " Restart the process after installing Apex.")
    return native


class EditingTeacher:
    def __init__(self, model_dir, *, device="cuda:0"):
        require_native_t5_norm()
        from diffusers import FluxKontextPipeline
        self.device = torch.device(device)
        self.pipe = FluxKontextPipeline.from_pretrained(
            str(model_dir), local_files_only=True, torch_dtype=torch.bfloat16).to(self.device)
        for model in (self.pipe.transformer, self.pipe.vae,
                      self.pipe.text_encoder, self.pipe.text_encoder_2):
            model.eval().requires_grad_(False)
        self.pipe.set_progress_bar_config(disable=True)
        if self.pipe.vae_scale_factor != 8 or self.pipe.latent_channels != 16:
            raise ValueError("Unexpected editing-teacher VAE geometry")
        config = self.pipe.transformer.config
        if not config.guidance_embeds or config.in_channels != PACKED_WIDTH:
            raise ValueError("Unexpected editing-teacher transformer")

    def source_pixels(self, image):
        from diffusers.pipelines.flux.pipeline_flux_kontext import PREFERRED_KONTEXT_RESOLUTIONS
        pipe = self.pipe
        h, w = pipe.image_processor.get_default_height_width(image)
        _, w, h = min((abs(w / h - width / height), width, height)
                      for width, height in PREFERRED_KONTEXT_RESOLUTIONS)
        multiple = pipe.vae_scale_factor * 2
        w, h = w // multiple * multiple, h // multiple * multiple
        resized = pipe.image_processor.resize(image, h, w)
        return pipe.image_processor.preprocess(resized, h, w)

    @torch.inference_mode()
    def __call__(self, request):
        from PIL import Image
        from iris_opd.images import oriented
        state, sigma, (height, width) = validate_state(
            request["state"], request["sigma"], request["image_shape"])
        condition, pipe = request["condition"], self.pipe
        sources = condition.get("input_image_refs", [])
        if len(sources) != 1:
            raise ValueError("Editing requires exactly one source image")
        with Image.open(Path(sources[0])) as source:
            image = oriented(source).convert("RGB")
        prompt = condition["prompt"]
        if len(pipe.tokenizer_2(prompt, truncation=False)["input_ids"]) > 512:
            raise ValueError("Editing prompt exceeds the teacher's 512-token T5 limit")
        embeds, pooled, text_ids = pipe.encode_prompt(
            prompt=prompt, device=self.device, max_sequence_length=512, num_images_per_prompt=1)
        pixels = self.source_pixels(image)
        target_rows = state.shape[0]
        packed = bagel_to_flux(state, target_rows).to(device=self.device, dtype=embeds.dtype)
        latents, source_latents, target_ids, source_ids = pipe.prepare_latents(
            image=pixels, batch_size=1, num_channels_latents=16, height=height, width=width,
            dtype=embeds.dtype, device=self.device, generator=None, latents=packed)
        if not torch.equal(latents, packed):
            raise ValueError("Native latent preparation modified the student state")
        if source_latents is None or source_ids is None:
            raise ValueError("Missing clean source-image conditioning")
        if (tuple(target_ids.shape) != (target_rows, 3)
                or not bool((target_ids[:, 0] == 0).all())
                or not bool((source_ids[:, 0] == 1).all())):
            raise ValueError("Native source/target position IDs do not match")
        physical_time = torch.tensor([sigma], device=self.device, dtype=torch.float32) * 1000
        timestep = physical_time.to(latents.dtype) / 1000
        raw = pipe.transformer(
            hidden_states=torch.cat([latents, source_latents], dim=1), timestep=timestep,
            guidance=torch.full([1], 2.5, device=self.device, dtype=torch.float32),
            pooled_projections=pooled, encoder_hidden_states=embeds, txt_ids=text_ids,
            img_ids=torch.cat([target_ids, source_ids], dim=0),
            joint_attention_kwargs=None, return_dict=False)[0]
        if tuple(raw.shape) != (1, target_rows + source_latents.shape[1], PACKED_WIDTH):
            raise ValueError("Native editing field has an unexpected shape")
        velocity = flux_to_bagel(raw[:, :target_rows].float(), target_rows).cpu()
        if not bool(torch.isfinite(velocity).all()):
            raise FloatingPointError("Editing teacher returned non-finite velocities")
        return {"velocity": velocity}
