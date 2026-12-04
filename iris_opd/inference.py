# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""BAGEL understanding, generation and editing with optional reasoning."""
from __future__ import annotations

import copy
import random
import re
import sys
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

import numpy as np
import torch
from PIL import Image

GENERATION_SYSTEM_PROMPT = """You should first think about the planning process in the mind and then generate the image. 
The planning process is enclosed within <think> </think> tags, i.e. <think> planning process here </think> image here"""
UNDERSTANDING_SYSTEM_PROMPT = """You should first think about the reasoning process in the mind and then provide the user with the answer. 
The reasoning process is enclosed within <think> </think> tags, i.e. <think> reasoning process here </think> answer here"""


def set_seed(seed):
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed(int(seed))
        torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _to_device(values, device):
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in values.items()
    }


def _scale_size(width, height, scale):
    return (
        max(16, int(round(round(width * scale) / 16) * 16)),
        max(16, int(round(round(height * scale) / 16) * 16)),
    )


def _validate_integer(name, value, *, minimum=1, maximum=None, multiple=1):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    if value < minimum or (maximum is not None and value > maximum):
        bounds = (
            f"between {minimum} and {maximum}" if maximum is not None else f"at least {minimum}"
        )
        raise ValueError(f"{name} must be {bounds}")
    if value % multiple:
        raise ValueError(f"{name} must be a multiple of {multiple}")


@dataclass
class InferenceResult:
    text: str = ""
    thinking: str = ""
    image: Image.Image | None = None
    output_tokens: int = 0


class BAGELInference:
    """Load a checkpoint once and call any of the three task methods.

    ``understanding_only`` omits the image-generation branch and VAE when only
    text answers are needed. Image generation uses the checkpoint's native VAE.
    """

    def __init__(self, model_path, device="cuda:0", understanding_only=False):
        import yaml
        from safetensors.torch import load_file

        self.device = torch.device(f"cuda:{device}" if isinstance(device, int) else device)
        if self.device.type != "cuda":
            raise ValueError("BAGEL inference requires a CUDA device")
        torch.cuda.set_device(self.device)
        root = Path(__file__).resolve().parents[1] / "third_party" / "bagel"
        sys.path.insert(0, str(root))
        from data.data_utils import add_special_tokens, pil_img2rgb
        from data.transforms import ImageTransform
        from modeling.autoencoder import load_ae
        from modeling.bagel import (
            Bagel,
            BagelConfig,
            Qwen2Config,
            Qwen2ForCausalLM,
            SiglipVisionConfig,
            SiglipVisionModel,
        )
        from modeling.bagel.qwen2_navit import NaiveCache
        from modeling.qwen2 import Qwen2Tokenizer

        self.cache_class, self.rgb = NaiveCache, pil_img2rgb
        path = Path(model_path).resolve()
        llm = Qwen2Config.from_json_file(str(path / "llm_config.json"))
        llm.qk_norm, llm.tie_word_embeddings = True, False
        llm.layer_module = "Qwen2MoTDecoderLayer"
        vit = SiglipVisionConfig.from_json_file(str(path / "vit_config.json"))
        vit.rope = False
        vit.num_hidden_layers -= 1
        self.vae = None
        config = dict(
            visual_gen=not understanding_only,
            visual_und=True,
            llm_config=llm,
            vit_config=vit,
            vit_max_num_patch_per_side=70,
            connector_act="gelu_pytorch_tanh",
        )
        if not understanding_only:
            self.vae, vae_config = load_ae(local_path=str(path / "ae.safetensors"))
            config.update(vae_config=vae_config, latent_patch_size=2, max_latent_size=64)
        self.model = Bagel(Qwen2ForCausalLM(llm), SiglipVisionModel(vit), BagelConfig(**config))
        self.model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit)
        weights = load_file(str(path / "ema.safetensors"), device="cpu")
        missing, unexpected = self.model.load_state_dict(weights, strict=False)
        if missing:
            raise ValueError(f"Checkpoint is missing model weights: {missing}")
        if unexpected and not understanding_only:
            raise ValueError(f"Unexpected checkpoint weights: {unexpected}")
        del weights
        self.model = self.model.to(self.device).eval()
        self.model.requires_grad_(False)
        if self.vae is not None:
            self.vae = self.vae.to(self.device).eval()
            self.vae.requires_grad_(False)
        self.tokenizer = Qwen2Tokenizer.from_pretrained(str(path), local_files_only=True)
        self.tokenizer, self.token_ids, _ = add_special_tokens(self.tokenizer)
        self.vae_transform = ImageTransform(1024, 512, 16)
        self.vit_transform = ImageTransform(980, 378, 14)
        with (root / "data/configs/example.yaml").open() as stream:
            transform = yaml.safe_load(stream)["vlm_sft"]["image_transform_args"]
        self.understanding_transform = ImageTransform(**transform)

    def _images(self, images):
        if isinstance(images, (str, Path, Image.Image)):
            images = [images]
        result = []
        for image in images:
            if isinstance(image, Image.Image):
                result.append(self.rgb(image))
            else:
                with Image.open(image) as opened:
                    result.append(self.rgb(opened))
        return result

    @torch.no_grad()
    def understand(
        self,
        images,
        prompt,
        *,
        think=False,
        max_new_tokens=2048,
        seed=0,
        do_sample=False,
        temperature=0.3,
    ):
        _validate_integer("max_new_tokens", max_new_tokens)
        set_seed(seed)
        images = self._images(images)
        cache = self.cache_class(self.model.config.llm_config.num_hidden_layers)
        lengths, positions = [0], [0]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if think:
                values, lengths, positions = self.model.prepare_prompts(
                    curr_kvlens=lengths,
                    curr_rope=positions,
                    prompts=[UNDERSTANDING_SYSTEM_PROMPT],
                    tokenizer=self.tokenizer,
                    new_token_ids=self.token_ids,
                )
                cache = self.model.forward_cache_update_text(
                    cache, **_to_device(values, self.device)
                )
            for image in images:
                values, lengths, positions = self.model.prepare_vit_images(
                    curr_kvlens=lengths,
                    curr_rope=positions,
                    images=[image],
                    transforms=self.understanding_transform,
                    new_token_ids=self.token_ids,
                )
                cache = self.model.forward_cache_update_vit(
                    cache, **_to_device(values, self.device)
                )
            values, lengths, positions = self.model.prepare_prompts(
                curr_kvlens=lengths,
                curr_rope=positions,
                prompts=[prompt],
                tokenizer=self.tokenizer,
                new_token_ids=self.token_ids,
            )
            cache = self.model.forward_cache_update_text(cache, **_to_device(values, self.device))
            values = self.model.prepare_start_tokens(lengths, positions, self.token_ids)
            tokens = self.model.generate_text(
                past_key_values=cache,
                max_length=int(max_new_tokens) + 1,
                do_sample=do_sample,
                temperature=temperature,
                end_token_id=self.token_ids["eos_token_id"],
                **_to_device(values, self.device),
            )
        output = self.tokenizer.decode(tokens[:, 0])
        text = output.split("<|im_end|>")[0].split("<|im_start|>")[1]
        match = re.search(r"<think>(.*?)</think>", text, flags=re.S)
        return InferenceResult(
            text=text,
            thinking=match.group(1).strip() if match else "",
            output_tokens=max(0, len(tokens) - 1),
        )

    @torch.no_grad()
    def generate(
        self,
        prompt,
        *,
        think=False,
        seed=0,
        resolution=1024,
        num_timesteps=50,
        cfg_scale=4.0,
        cfg_interval=None,
        cfg_renorm_min=0.0,
        timestep_shift=3.0,
        max_new_tokens=2048,
    ):
        _validate_integer("max_new_tokens", max_new_tokens)
        _validate_integer("num_timesteps", num_timesteps, minimum=2)
        _validate_integer("resolution", resolution, minimum=16, maximum=1024, multiple=16)
        if self.vae is None:
            raise ValueError("Load with understanding_only=False for image generation")
        set_seed(seed)
        interval = (
            tuple(cfg_interval)
            if cfg_interval is not None
            else ((0.4, 1.0) if think else (0.0, 1.0))
        )
        options = dict(
            prompt=prompt,
            num_timesteps=num_timesteps,
            cfg_scale=cfg_scale,
            cfg_interval=interval,
            cfg_renorm_min=cfg_renorm_min,
            timestep_shift=timestep_shift,
            resolution=resolution,
            device=self.device,
        )
        if think:
            image, thought, output_tokens = self._generate_with_think(
                max_length=max_new_tokens, simple_think=False, **options
            )
            return InferenceResult(
                text=thought, thinking=thought, image=image, output_tokens=output_tokens
            )
        return InferenceResult(image=self._generate_image(num_images=1, **options)[0])

    @torch.no_grad()
    def edit(
        self,
        images,
        prompt,
        *,
        think=False,
        seed=0,
        num_timesteps=50,
        cfg_text_scale=4.0,
        cfg_img_scale=1.5,
        cfg_interval=(0.0, 1.0),
        cfg_renorm_min=0.0,
        cfg_renorm_type="text_channel",
        timestep_shift=3.0,
        max_image_size=1024,
        min_image_size=512,
        max_new_tokens=2048,
        preset="default",
    ):
        _validate_integer("max_new_tokens", max_new_tokens)
        _validate_integer("num_timesteps", num_timesteps, minimum=2)
        if self.vae is None:
            raise ValueError("Load with understanding_only=False for image editing")
        set_seed(seed)
        images = self._images(images)
        if not images:
            raise ValueError("Editing requires at least one source image")
        options = dict(
            prompt=prompt,
            num_timesteps=num_timesteps,
            cfg_text_scale=cfg_text_scale,
            cfg_img_scale=cfg_img_scale,
            cfg_interval=tuple(cfg_interval),
            cfg_renorm_min=cfg_renorm_min,
            cfg_renorm_type=cfg_renorm_type,
            timestep_shift=timestep_shift,
            max_image_size=max_image_size,
            min_image_size=min_image_size,
            device=self.device,
        )
        if preset == "gedit":
            if think or len(images) != 1:
                raise ValueError("The GEdit preset requires one source image and think=False")
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                image = self._edit_serial(
                    image=images[0],
                    seed=seed,
                    use_vit=True,
                    use_think=False,
                    cfg_type="serial_text_img",
                    **options,
                )
            return InferenceResult(image=image)
        if preset != "default":
            raise ValueError(f"Unknown editing preset: {preset}")
        if think:
            image, thought, output_tokens = self._edit_with_think(
                images=images, max_length=max_new_tokens, simple_think=False, **options
            )
            return InferenceResult(
                text=thought, thinking=thought, image=image, output_tokens=output_tokens
            )
        return InferenceResult(image=self._edit_image(images=images, **options))

    def _generate_image(
        self,
        prompt,
        num_timesteps=50,
        cfg_scale=10.0,
        cfg_interval=[0, 1.0],
        cfg_renorm_min=0.0,
        timestep_shift=1.0,
        num_images=4,
        resolution=512,
        device=None,
    ):
        past_key_values = self.cache_class(self.model.config.llm_config.num_hidden_layers)
        newlens = [0] * num_images
        new_rope = [0] * num_images
        generation_input, newlens, new_rope = self.model.prepare_prompts(
            curr_kvlens=newlens,
            curr_rope=new_rope,
            prompts=[prompt] * num_images,
            tokenizer=self.tokenizer,
            new_token_ids=self.token_ids,
        )
        generation_input = _to_device(generation_input, device)
        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.float16):
                past_key_values = self.model.forward_cache_update_text(
                    past_key_values, **generation_input
                )
        generation_input = self.model.prepare_vae_latent(
            curr_kvlens=newlens,
            curr_rope=new_rope,
            image_sizes=[(resolution, resolution)] * num_images,
            new_token_ids=self.token_ids,
        )
        generation_input = _to_device(generation_input, device)
        cfg_past_key_values = self.cache_class(self.model.config.llm_config.num_hidden_layers)
        cfg_newlens = [0] * num_images
        cfg_new_rope = [0] * num_images
        generation_input_cfg = self.model.prepare_vae_latent_cfg(
            curr_kvlens=cfg_newlens,
            curr_rope=cfg_new_rope,
            image_sizes=[(resolution, resolution)] * num_images,
        )
        generation_input_cfg = _to_device(generation_input_cfg, device)
        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                unpacked_latent = self.model.generate_image(
                    past_key_values=past_key_values,
                    num_timesteps=num_timesteps,
                    cfg_text_scale=cfg_scale,
                    cfg_interval=cfg_interval,
                    cfg_renorm_min=cfg_renorm_min,
                    timestep_shift=timestep_shift,
                    cfg_text_past_key_values=cfg_past_key_values,
                    cfg_text_packed_position_ids=generation_input_cfg["cfg_packed_position_ids"],
                    cfg_text_key_values_lens=generation_input_cfg["cfg_key_values_lens"],
                    cfg_text_packed_query_indexes=generation_input_cfg["cfg_packed_query_indexes"],
                    cfg_text_packed_key_value_indexes=generation_input_cfg[
                        "cfg_packed_key_value_indexes"
                    ],
                    **generation_input,
                )
        image_list = []
        for latent in unpacked_latent:
            latent = latent.reshape(1, resolution // 16, resolution // 16, 2, 2, 16)
            latent = torch.einsum("nhwpqc->nchpwq", latent)
            latent = latent.reshape(1, 16, resolution // 8, resolution // 8)
            image = self.vae.decode(latent.to(device))
            tmpimage = (
                ((image * 0.5 + 0.5).clamp(0, 1)[0].permute(1, 2, 0) * 255)
                .to(torch.uint8)
                .cpu()
                .numpy()
            )
            tmpimage = Image.fromarray(tmpimage)
            image_list.append(tmpimage)
        return image_list

    def _generate_with_think(
        self,
        prompt,
        num_timesteps=50,
        cfg_scale=4.0,
        cfg_interval=[0, 1.0],
        cfg_renorm_min=0.0,
        timestep_shift=4.0,
        resolution=1024,
        max_length=2048,
        simple_think=False,
        device=None,
    ):
        h, w = (resolution, resolution)
        past_key_values = self.cache_class(self.model.config.llm_config.num_hidden_layers)
        newlens = [0]
        new_rope = [0]
        generation_input, newlens, new_rope = self.model.prepare_prompts(
            curr_kvlens=newlens,
            curr_rope=new_rope,
            prompts=[GENERATION_SYSTEM_PROMPT],
            tokenizer=self.tokenizer,
            new_token_ids=self.token_ids,
        )
        generation_input = _to_device(generation_input, device)
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            past_key_values = self.model.forward_cache_update_text(
                past_key_values, **generation_input
            )
        generation_input_cfg = self.model.prepare_vae_latent_cfg(
            curr_kvlens=newlens, curr_rope=new_rope, image_sizes=[(h, w)]
        )
        generation_input_cfg = _to_device(generation_input_cfg, device)
        generation_input, newlens, new_rope = self.model.prepare_prompts(
            curr_kvlens=newlens,
            curr_rope=new_rope,
            prompts=[prompt],
            tokenizer=self.tokenizer,
            new_token_ids=self.token_ids,
        )
        generation_input = _to_device(generation_input, device)
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            past_key_values = self.model.forward_cache_update_text(
                past_key_values, **generation_input
            )
        tmp_past_key_values = copy.deepcopy(past_key_values)
        tmp_generation_input = self.model.prepare_start_tokens(newlens, new_rope, self.token_ids)
        tmp_generation_input = _to_device(tmp_generation_input, device)
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            unpacked_latent = self.model.generate_text(
                past_key_values=tmp_past_key_values,
                max_length=max_length,
                do_sample=True,
                temperature=0.3,
                end_token_id=self.token_ids["eos_token_id"],
                **tmp_generation_input,
            )
            output = self.tokenizer.decode(unpacked_latent[:, 0])
            think_output = output.split("<|im_end|>")[0].split("<|im_start|>")[1]
            output_tokens = max(0, len(unpacked_latent) - 1)
        if simple_think:
            think_output_list = think_output.split("</think>")
            if think_output_list[1] != "":
                think_output = think_output_list[1].strip()
        generation_input, newlens, new_rope = self.model.prepare_prompts(
            curr_kvlens=newlens,
            curr_rope=new_rope,
            prompts=[think_output],
            tokenizer=self.tokenizer,
            new_token_ids=self.token_ids,
        )
        generation_input = _to_device(generation_input, device)
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            past_key_values = self.model.forward_cache_update_text(
                past_key_values, **generation_input
            )
        generation_input = self.model.prepare_vae_latent(
            curr_kvlens=newlens,
            curr_rope=new_rope,
            image_sizes=[(h, w)],
            new_token_ids=self.token_ids,
        )
        generation_input = _to_device(generation_input, device)
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            unpacked_latent = self.model.generate_image(
                past_key_values=past_key_values,
                num_timesteps=num_timesteps,
                cfg_text_scale=cfg_scale,
                cfg_interval=cfg_interval,
                timestep_shift=timestep_shift,
                cfg_renorm_min=cfg_renorm_min,
                cfg_renorm_type="global",
                cfg_text_past_key_values=None,
                cfg_text_packed_position_ids=generation_input_cfg["cfg_packed_position_ids"],
                cfg_text_key_values_lens=generation_input_cfg["cfg_key_values_lens"],
                cfg_text_packed_query_indexes=generation_input_cfg["cfg_packed_query_indexes"],
                cfg_text_packed_key_value_indexes=generation_input_cfg[
                    "cfg_packed_key_value_indexes"
                ],
                **generation_input,
            )
        latent0 = unpacked_latent[0]
        latent0 = latent0.reshape(1, h // 16, w // 16, 2, 2, 16)
        latent0 = torch.einsum("nhwpqc->nchpwq", latent0)
        latent0 = latent0.reshape(1, 16, h // 8, w // 8)
        image = self.vae.decode(latent0.to(device))
        tmpimage = (
            ((image * 0.5 + 0.5).clamp(0, 1)[0].permute(1, 2, 0) * 255)
            .to(torch.uint8)
            .cpu()
            .numpy()
        )
        tmpimage = Image.fromarray(tmpimage)
        return (tmpimage, think_output, output_tokens)

    def _edit_image(
        self,
        images,
        prompt,
        num_timesteps=50,
        cfg_text_scale=4.0,
        cfg_img_scale=2.0,
        cfg_interval=[0, 1.0],
        cfg_renorm_min=0.0,
        cfg_type="serial_text_img",
        cfg_renorm_type="text_channel",
        timestep_shift=3.0,
        max_image_size=1024,
        min_image_size=512,
        img_size=None,
        device=None,
    ):
        if img_size is None:
            w, h = images[0].size
            scale = min(max_image_size / max(w, h), 1.0)
            scale = max(scale, min_image_size / min(w, h))
            w, h = _scale_size(w, h, scale)
        else:
            h, w = img_size
        if max(w, h) > max_image_size:
            scale = max_image_size / max(w, h)
            w, h = _scale_size(w, h, scale)
        past_key_values = self.cache_class(self.model.config.llm_config.num_hidden_layers)
        newlens, new_rope = ([0], [0])
        for image in images:
            generation_input, newlens, new_rope = self.model.prepare_vae_images(
                curr_kvlens=newlens,
                curr_rope=new_rope,
                images=[image],
                transforms=self.vae_transform,
                new_token_ids=self.token_ids,
            )
            generation_input = _to_device(generation_input, device)
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                past_key_values = self.model.forward_cache_update_vae(
                    self.vae, past_key_values, **generation_input
                )
            generation_input, newlens, new_rope = self.model.prepare_vit_images(
                curr_kvlens=newlens,
                curr_rope=new_rope,
                images=[image],
                transforms=self.vit_transform,
                new_token_ids=self.token_ids,
            )
            generation_input = _to_device(generation_input, device)
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                past_key_values = self.model.forward_cache_update_vit(
                    past_key_values, **generation_input
                )
        cfg_text_past_key_values = copy.deepcopy(past_key_values)
        generation_input_cfg_text = self.model.prepare_vae_latent_cfg(
            curr_kvlens=newlens, curr_rope=new_rope, image_sizes=[(h, w)]
        )
        generation_input_cfg_text = _to_device(generation_input_cfg_text, device)
        cfg_img_past_key_values = self.cache_class(self.model.config.llm_config.num_hidden_layers)
        cfg_img_newlens = [0]
        cfg_img_new_rope = [0]
        generation_input_cfg_img, cfg_img_newlens, cfg_img_new_rope = self.model.prepare_prompts(
            curr_kvlens=cfg_img_newlens,
            curr_rope=cfg_img_new_rope,
            prompts=[prompt],
            tokenizer=self.tokenizer,
            new_token_ids=self.token_ids,
        )
        generation_input_cfg_img = _to_device(generation_input_cfg_img, device)
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            cfg_img_past_key_values = self.model.forward_cache_update_text(
                cfg_img_past_key_values, **generation_input_cfg_img
            )
        generation_input_cfg_img = self.model.prepare_vae_latent_cfg(
            curr_kvlens=cfg_img_newlens, curr_rope=cfg_img_new_rope, image_sizes=[(h, w)]
        )
        generation_input_cfg_img = _to_device(generation_input_cfg_img, device)
        generation_input, newlens, new_rope = self.model.prepare_prompts(
            curr_kvlens=newlens,
            curr_rope=new_rope,
            prompts=[prompt],
            tokenizer=self.tokenizer,
            new_token_ids=self.token_ids,
        )
        generation_input = _to_device(generation_input, device)
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            past_key_values = self.model.forward_cache_update_text(
                past_key_values, **generation_input
            )
        generation_input = self.model.prepare_vae_latent(
            curr_kvlens=newlens,
            curr_rope=new_rope,
            image_sizes=[(h, w)],
            new_token_ids=self.token_ids,
        )
        generation_input = _to_device(generation_input, device)
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            unpacked_latent = self.model.generate_image(
                past_key_values=past_key_values,
                cfg_text_past_key_values=cfg_text_past_key_values,
                cfg_img_past_key_values=cfg_img_past_key_values,
                num_timesteps=num_timesteps,
                cfg_text_scale=cfg_text_scale,
                cfg_img_scale=cfg_img_scale,
                cfg_type=cfg_type,
                cfg_interval=cfg_interval,
                cfg_renorm_min=cfg_renorm_min,
                cfg_renorm_type=cfg_renorm_type,
                timestep_shift=timestep_shift,
                **generation_input,
                cfg_text_packed_position_ids=generation_input_cfg_text["cfg_packed_position_ids"],
                cfg_text_packed_query_indexes=generation_input_cfg_text["cfg_packed_query_indexes"],
                cfg_text_key_values_lens=generation_input_cfg_text["cfg_key_values_lens"],
                cfg_text_packed_key_value_indexes=generation_input_cfg_text[
                    "cfg_packed_key_value_indexes"
                ],
                cfg_img_packed_position_ids=generation_input_cfg_img["cfg_packed_position_ids"],
                cfg_img_packed_query_indexes=generation_input_cfg_img["cfg_packed_query_indexes"],
                cfg_img_key_values_lens=generation_input_cfg_img["cfg_key_values_lens"],
                cfg_img_packed_key_value_indexes=generation_input_cfg_img[
                    "cfg_packed_key_value_indexes"
                ],
            )
        latent = unpacked_latent[0]
        latent = latent.reshape(1, h // 16, w // 16, 2, 2, 16)
        latent = torch.einsum("nhwpqc->nchpwq", latent)
        latent = latent.reshape(1, 16, h // 8, w // 8)
        tmpimage = self.vae.decode(latent)
        tmpimage = (
            ((tmpimage * 0.5 + 0.5).clamp(0, 1)[0].permute(1, 2, 0) * 255)
            .to(torch.uint8)
            .cpu()
            .numpy()
        )
        tmpimage = Image.fromarray(tmpimage)
        return tmpimage

    def _edit_with_think(
        self,
        images,
        prompt,
        num_timesteps=50,
        cfg_text_scale=4.0,
        cfg_img_scale=2.0,
        cfg_interval=[0, 1.0],
        cfg_renorm_min=0.0,
        cfg_type="serial_text_img",
        cfg_renorm_type="text_channel",
        timestep_shift=3.0,
        max_image_size=1024,
        min_image_size=512,
        img_size=None,
        max_length=2048,
        simple_think=False,
        device=None,
    ):
        if img_size is None:
            w, h = images[0].size
            scale = min(max_image_size / max(w, h), 1.0)
            scale = max(scale, min_image_size / min(w, h))
            w, h = _scale_size(w, h, scale)
        else:
            h, w = img_size
        if max(w, h) > max_image_size:
            scale = max_image_size / max(w, h)
            w, h = _scale_size(w, h, scale)
        past_key_values = self.cache_class(self.model.config.llm_config.num_hidden_layers)
        newlens = [0]
        new_rope = [0]
        generation_input, newlens, new_rope = self.model.prepare_prompts(
            curr_kvlens=newlens,
            curr_rope=new_rope,
            prompts=[GENERATION_SYSTEM_PROMPT],
            tokenizer=self.tokenizer,
            new_token_ids=self.token_ids,
        )
        generation_input = _to_device(generation_input, device)
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            past_key_values = self.model.forward_cache_update_text(
                past_key_values, **generation_input
            )
        for image in images:
            generation_input, newlens, new_rope = self.model.prepare_vae_images(
                curr_kvlens=newlens,
                curr_rope=new_rope,
                images=[image],
                transforms=self.vae_transform,
                new_token_ids=self.token_ids,
            )
            generation_input = _to_device(generation_input, device)
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                past_key_values = self.model.forward_cache_update_vae(
                    self.vae, past_key_values, **generation_input
                )
            generation_input, newlens, new_rope = self.model.prepare_vit_images(
                curr_kvlens=newlens,
                curr_rope=new_rope,
                images=[image],
                transforms=self.vit_transform,
                new_token_ids=self.token_ids,
            )
            generation_input = _to_device(generation_input, device)
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                past_key_values = self.model.forward_cache_update_vit(
                    past_key_values, **generation_input
                )
        tmp_past_key_values = copy.deepcopy(past_key_values)
        tmp_newlens = copy.deepcopy(newlens)
        tmp_new_rope = copy.deepcopy(new_rope)
        tmp_generation_input, tmp_newlens, tmp_new_rope = self.model.prepare_prompts(
            curr_kvlens=tmp_newlens,
            curr_rope=tmp_new_rope,
            prompts=[prompt],
            tokenizer=self.tokenizer,
            new_token_ids=self.token_ids,
        )
        tmp_generation_input = _to_device(tmp_generation_input, device)
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            tmp_past_key_values = self.model.forward_cache_update_text(
                tmp_past_key_values, **tmp_generation_input
            )
        tmp_generation_input = self.model.prepare_start_tokens(
            tmp_newlens, tmp_new_rope, self.token_ids
        )
        tmp_generation_input = _to_device(tmp_generation_input, device)
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            unpacked_latent = self.model.generate_text(
                past_key_values=tmp_past_key_values,
                max_length=max_length,
                do_sample=True,
                temperature=0.3,
                end_token_id=self.token_ids["eos_token_id"],
                **tmp_generation_input,
            )
            output = self.tokenizer.decode(unpacked_latent[:, 0])
            think_output = output.split("<|im_end|>")[0].split("<|im_start|>")[1]
            output_tokens = max(0, len(unpacked_latent) - 1)
        if simple_think:
            think_output_list = think_output.split("</think>")
            if think_output_list[1] != "":
                think_output = think_output_list[1].strip()
        cfg_text_past_key_values = copy.deepcopy(past_key_values)
        generation_input_cfg_text = self.model.prepare_vae_latent_cfg(
            curr_kvlens=newlens, curr_rope=new_rope, image_sizes=[(h, w)]
        )
        generation_input_cfg_text = _to_device(generation_input_cfg_text, device)
        cfg_img_past_key_values = self.cache_class(self.model.config.llm_config.num_hidden_layers)
        cfg_img_newlens = [0]
        cfg_img_new_rope = [0]
        generation_input_cfg_img, cfg_img_newlens, cfg_img_new_rope = self.model.prepare_prompts(
            curr_kvlens=cfg_img_newlens,
            curr_rope=cfg_img_new_rope,
            prompts=[GENERATION_SYSTEM_PROMPT],
            tokenizer=self.tokenizer,
            new_token_ids=self.token_ids,
        )
        generation_input_cfg_img = _to_device(generation_input_cfg_img, device)
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            cfg_img_past_key_values = self.model.forward_cache_update_text(
                cfg_img_past_key_values, **generation_input_cfg_img
            )
        generation_input_cfg_img, cfg_img_newlens, cfg_img_new_rope = self.model.prepare_prompts(
            curr_kvlens=cfg_img_newlens,
            curr_rope=cfg_img_new_rope,
            prompts=[prompt],
            tokenizer=self.tokenizer,
            new_token_ids=self.token_ids,
        )
        generation_input_cfg_img = _to_device(generation_input_cfg_img, device)
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            cfg_img_past_key_values = self.model.forward_cache_update_text(
                cfg_img_past_key_values, **generation_input_cfg_img
            )
        generation_input_cfg_img, cfg_img_newlens, cfg_img_new_rope = self.model.prepare_prompts(
            curr_kvlens=cfg_img_newlens,
            curr_rope=cfg_img_new_rope,
            prompts=[think_output],
            tokenizer=self.tokenizer,
            new_token_ids=self.token_ids,
        )
        generation_input_cfg_img = _to_device(generation_input_cfg_img, device)
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            cfg_img_past_key_values = self.model.forward_cache_update_text(
                cfg_img_past_key_values, **generation_input_cfg_img
            )
        generation_input_cfg_img = self.model.prepare_vae_latent_cfg(
            curr_kvlens=cfg_img_newlens, curr_rope=cfg_img_new_rope, image_sizes=[(h, w)]
        )
        generation_input_cfg_img = _to_device(generation_input_cfg_img, device)
        generation_input, newlens, new_rope = self.model.prepare_prompts(
            curr_kvlens=newlens,
            curr_rope=new_rope,
            prompts=[prompt],
            tokenizer=self.tokenizer,
            new_token_ids=self.token_ids,
        )
        generation_input = _to_device(generation_input, device)
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            past_key_values = self.model.forward_cache_update_text(
                past_key_values, **generation_input
            )
        generation_input, newlens, new_rope = self.model.prepare_prompts(
            curr_kvlens=newlens,
            curr_rope=new_rope,
            prompts=[think_output],
            tokenizer=self.tokenizer,
            new_token_ids=self.token_ids,
        )
        generation_input = _to_device(generation_input, device)
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            past_key_values = self.model.forward_cache_update_text(
                past_key_values, **generation_input
            )
        generation_input = self.model.prepare_vae_latent(
            curr_kvlens=newlens,
            curr_rope=new_rope,
            image_sizes=[(h, w)],
            new_token_ids=self.token_ids,
        )
        generation_input = _to_device(generation_input, device)
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            unpacked_latent = self.model.generate_image(
                past_key_values=past_key_values,
                cfg_text_past_key_values=cfg_text_past_key_values,
                cfg_img_past_key_values=cfg_img_past_key_values,
                num_timesteps=num_timesteps,
                cfg_text_scale=cfg_text_scale,
                cfg_img_scale=cfg_img_scale,
                cfg_type=cfg_type,
                cfg_interval=cfg_interval,
                cfg_renorm_min=cfg_renorm_min,
                cfg_renorm_type=cfg_renorm_type,
                timestep_shift=timestep_shift,
                **generation_input,
                cfg_text_packed_position_ids=generation_input_cfg_text["cfg_packed_position_ids"],
                cfg_text_packed_query_indexes=generation_input_cfg_text["cfg_packed_query_indexes"],
                cfg_text_key_values_lens=generation_input_cfg_text["cfg_key_values_lens"],
                cfg_text_packed_key_value_indexes=generation_input_cfg_text[
                    "cfg_packed_key_value_indexes"
                ],
                cfg_img_packed_position_ids=generation_input_cfg_img["cfg_packed_position_ids"],
                cfg_img_packed_query_indexes=generation_input_cfg_img["cfg_packed_query_indexes"],
                cfg_img_key_values_lens=generation_input_cfg_img["cfg_key_values_lens"],
                cfg_img_packed_key_value_indexes=generation_input_cfg_img[
                    "cfg_packed_key_value_indexes"
                ],
            )
        latent = unpacked_latent[0]
        latent = latent.reshape(1, h // 16, w // 16, 2, 2, 16)
        latent = torch.einsum("nhwpqc->nchpwq", latent)
        latent = latent.reshape(1, 16, h // 8, w // 8)
        tmpimage = self.vae.decode(latent)
        tmpimage = (
            ((tmpimage * 0.5 + 0.5).clamp(0, 1)[0].permute(1, 2, 0) * 255)
            .to(torch.uint8)
            .cpu()
            .numpy()
        )
        tmpimage = Image.fromarray(tmpimage)
        return (tmpimage, think_output, output_tokens)

    def _edit_serial(
        self,
        image,
        prompt,
        num_timesteps=50,
        cfg_text_scale=8.0,
        cfg_img_scale=1.5,
        cfg_type="parallel",
        cfg_interval=[0.4, 1.0],
        cfg_renorm_min=0.0,
        cfg_renorm_type="global",
        timestep_shift=3.0,
        temperature=0.3,
        max_image_size=512,
        min_image_size=256,
        stride=16,
        seed=42,
        use_vit=False,
        use_think=False,
        device="cuda",
    ):

        def _make_divisible(value, stride):
            return max(stride, int(round(value / stride) * stride))

        def _apply_scale(width, height, scale):
            new_width = round(width * scale)
            new_height = round(height * scale)
            new_width = _make_divisible(new_width, stride)
            new_height = _make_divisible(new_height, stride)
            return (new_width, new_height)

        set_seed(seed)
        w, h = image.size
        scale = min(max_image_size / max(w, h), 1.0)
        scale = max(scale, min_image_size / min(w, h))
        w, h = _apply_scale(w, h, scale)
        if max(w, h) > max_image_size:
            scale = max_image_size / max(w, h)
            w, h = _apply_scale(w, h, scale)
        past_key_values = self.cache_class(self.model.config.llm_config.num_hidden_layers)
        newlens = [0]
        new_rope = [0]
        if use_think:
            GENERATION_SYSTEM_PROMPT = "You should first think about the planning process in the mind and then generate the image. \nThe planning process is enclosed within <think> </think> tags, i.e. <think> planning process here </think> image here"
            generation_input, newlens, new_rope = self.model.prepare_prompts(
                curr_kvlens=newlens,
                curr_rope=new_rope,
                prompts=[GENERATION_SYSTEM_PROMPT],
                tokenizer=self.tokenizer,
                new_token_ids=self.token_ids,
            )
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                generation_input = _to_device(generation_input, device)
                past_key_values = self.model.forward_cache_update_text(
                    past_key_values, **generation_input
                )
        generation_input, newlens, new_rope = self.model.prepare_vae_images(
            curr_kvlens=newlens,
            curr_rope=new_rope,
            images=[image],
            transforms=self.vae_transform,
            new_token_ids=self.token_ids,
            timestep=0.0,
        )
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            generation_input = _to_device(generation_input, device)
            past_key_values = self.model.forward_cache_update_vae(
                self.vae, past_key_values, **generation_input
            )
        if use_vit:
            generation_input, newlens, new_rope = self.model.prepare_vit_images(
                curr_kvlens=newlens,
                curr_rope=new_rope,
                images=[image],
                transforms=self.vit_transform,
                new_token_ids=self.token_ids,
            )
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                generation_input = _to_device(generation_input, device)
                past_key_values = self.model.forward_cache_update_vit(
                    past_key_values, **generation_input
                )
        cfg_text_past_key_values = copy.deepcopy(past_key_values)
        generation_input_cfg_text = self.model.prepare_vae_latent_cfg(
            curr_kvlens=newlens, curr_rope=new_rope, image_sizes=[(h, w)]
        )
        generation_input, newlens, new_rope = self.model.prepare_prompts(
            curr_kvlens=newlens,
            curr_rope=new_rope,
            prompts=[prompt],
            tokenizer=self.tokenizer,
            new_token_ids=self.token_ids,
        )
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            generation_input = _to_device(generation_input, device)
            past_key_values = self.model.forward_cache_update_text(
                past_key_values, **generation_input
            )
        if use_think:
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                tmp_generation_input = self.model.prepare_start_tokens(
                    newlens, new_rope, self.token_ids
                )
                tmp_generation_input = _to_device(tmp_generation_input, device)
                unpacked_latent = self.model.generate_text(
                    past_key_values=copy.deepcopy(past_key_values),
                    max_length=10240,
                    do_sample=True,
                    temperature=temperature,
                    end_token_id=self.token_ids["eos_token_id"],
                    **tmp_generation_input,
                )
                output = self.tokenizer.decode(unpacked_latent[:, 0])
                think_output = output.split("<|im_end|>")[0].split("<|im_start|>")[1]
            generation_input, newlens, new_rope = self.model.prepare_prompts(
                curr_kvlens=newlens,
                curr_rope=new_rope,
                prompts=[think_output],
                tokenizer=self.tokenizer,
                new_token_ids=self.token_ids,
            )
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                generation_input = _to_device(generation_input, device)
                past_key_values = self.model.forward_cache_update_text(
                    past_key_values, **generation_input
                )
        generation_input = self.model.prepare_vae_latent(
            curr_kvlens=newlens,
            curr_rope=new_rope,
            image_sizes=[(h, w)],
            new_token_ids=self.token_ids,
        )
        cfg_img_past_key_values = self.cache_class(self.model.config.llm_config.num_hidden_layers)
        cfg_img_newlens = [0]
        cfg_img_new_rope = [0]
        if use_think:
            cfg_img_texts = [GENERATION_SYSTEM_PROMPT, prompt, think_output]
        else:
            cfg_img_texts = [prompt]
        for text in cfg_img_texts:
            generation_input_cfg_img, cfg_img_newlens, cfg_img_new_rope = (
                self.model.prepare_prompts(
                    curr_kvlens=cfg_img_newlens,
                    curr_rope=cfg_img_new_rope,
                    prompts=[text],
                    tokenizer=self.tokenizer,
                    new_token_ids=self.token_ids,
                )
            )
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                generation_input_cfg_img = _to_device(generation_input_cfg_img, device)
                cfg_img_past_key_values = self.model.forward_cache_update_text(
                    cfg_img_past_key_values, **generation_input_cfg_img
                )
        generation_input_cfg_img = self.model.prepare_vae_latent_cfg(
            curr_kvlens=cfg_img_newlens, curr_rope=cfg_img_new_rope, image_sizes=[(h, w)]
        )
        cfg_text_args = {
            "cfg_text_packed_position_ids": generation_input_cfg_text["cfg_packed_position_ids"],
            "cfg_text_packed_query_indexes": generation_input_cfg_text["cfg_packed_query_indexes"],
            "cfg_text_key_values_lens": generation_input_cfg_text["cfg_key_values_lens"],
            "cfg_text_packed_key_value_indexes": generation_input_cfg_text[
                "cfg_packed_key_value_indexes"
            ],
        }
        cfg_img_args = {
            "cfg_img_packed_position_ids": generation_input_cfg_img["cfg_packed_position_ids"],
            "cfg_img_packed_query_indexes": generation_input_cfg_img["cfg_packed_query_indexes"],
            "cfg_img_key_values_lens": generation_input_cfg_img["cfg_key_values_lens"],
            "cfg_img_packed_key_value_indexes": generation_input_cfg_img[
                "cfg_packed_key_value_indexes"
            ],
        }
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            generation_input = _to_device(generation_input, device)
            cfg_text_args = _to_device(cfg_text_args, device)
            cfg_img_args = _to_device(cfg_img_args, device)
            unpacked_latent = self.model.generate_image(
                past_key_values=past_key_values,
                cfg_text_past_key_values=cfg_text_past_key_values,
                cfg_img_past_key_values=cfg_img_past_key_values,
                num_timesteps=num_timesteps,
                cfg_text_scale=cfg_text_scale,
                cfg_img_scale=cfg_img_scale,
                cfg_type=cfg_type,
                cfg_interval=cfg_interval,
                cfg_renorm_min=cfg_renorm_min,
                cfg_renorm_type=cfg_renorm_type,
                timestep_shift=timestep_shift,
                **generation_input,
                **cfg_text_args,
                **cfg_img_args,
            )
        latent0 = unpacked_latent[0]
        latent0 = latent0.reshape(1, h // 16, w // 16, 2, 2, 16)
        latent0 = torch.einsum("nhwpqc->nchpwq", latent0)
        latent0 = latent0.reshape(1, 16, h // 8, w // 8)
        image = self.vae.decode(latent0)
        edited_image = (
            ((image * 0.5 + 0.5).clamp(0, 1)[0].permute(1, 2, 0) * 255)
            .to(torch.uint8)
            .cpu()
            .numpy()
        )
        edited_image = Image.fromarray(edited_image)
        return edited_image
