"""Native BAGEL model construction, packed training, and per-record preprocessing."""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import importlib
import math
from pathlib import Path
import sys
from types import ModuleType
from typing import Any
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from ..dependencies import REPOSITORY, source_directory
from ..images import oriented
from ..losses import response_cross_entropy, reachable_sigma_grid

PROJECT_ROOT = REPOSITORY
FIXED_PARAMETERS = {"latent_pos_embed.pos_embed", "vit_pos_embed.pos_embed"}
OFFICIAL_BAGEL_DATA_CONFIG = source_directory("bagel") / "data/configs/example.yaml"
DEFAULT_IMAGE_TRANSFORM_MAX_PIXELS = 14 * 14 * 9 * 1024
SIGMA_STREAM_OFFSET = 1371544158


def apply_timestep_shift(sigma, shift: float):
    factor = float(shift)
    if factor <= 0.0:
        raise ValueError(f"timestep_shift must be positive, got {shift}")
    if factor == 1.0:
        return sigma
    return factor * sigma / (1.0 + (factor - 1.0) * sigma)


@lru_cache(maxsize=1)
def official_vlm_transform_args() -> dict:
    """Load understanding image-transform parameters from the bundled BAGEL config."""
    import yaml

    if not OFFICIAL_BAGEL_DATA_CONFIG.is_file():
        raise FileNotFoundError(
            f"Official BAGEL data config is absent: {OFFICIAL_BAGEL_DATA_CONFIG}. The understanding ViT geometry is defined there; refusing to fall back to a hardcoded value."
        )
    args = yaml.safe_load(OFFICIAL_BAGEL_DATA_CONFIG.read_text())["vlm_sft"]["image_transform_args"]
    expected = {"max_image_size", "min_image_size", "image_stride", "max_pixels"}
    if set(args) != expected:
        raise ValueError(f"Unexpected vlm_sft image_transform_args keys: {sorted(args)}")
    return dict(args)


@lru_cache(maxsize=1)
def official_image_transform_args() -> dict:
    """Load image-generation and editing transforms from the bundled BAGEL config."""
    import yaml

    if not OFFICIAL_BAGEL_DATA_CONFIG.is_file():
        raise FileNotFoundError(
            f"Official BAGEL data config is absent: {OFFICIAL_BAGEL_DATA_CONFIG}. The image geometries are defined there; refusing to fall back to hardcoded values."
        )
    config = yaml.safe_load(OFFICIAL_BAGEL_DATA_CONFIG.read_text())
    out = {
        "vlm_sft": dict(config["vlm_sft"]["image_transform_args"]),
        "t2i_pretrain": dict(config["t2i_pretrain"]["image_transform_args"]),
        "unified_edit": dict(config["unified_edit"]["image_transform_args"]),
        "unified_edit_vit": dict(config["unified_edit"]["vit_image_transform_args"]),
    }
    for section, args in out.items():
        missing = {"max_image_size", "min_image_size", "image_stride"} - set(args)
        if missing:
            raise ValueError(f"Official {section} image_transform_args lacks {sorted(missing)}")
    return out


def dynamic_image_shape(
    width: int,
    height: int,
    *,
    max_image_size: int,
    min_image_size: int,
    image_stride: int,
    max_pixels: int,
) -> tuple[int, int]:
    """Compute the native aspect-preserving resize, including both rounding stages."""

    def divisible(value: int) -> int:
        return max(image_stride, int(round(value / image_stride) * image_stride))

    def apply_scale(w, h, factor):
        return (divisible(round(w * factor)), divisible(round(h * factor)))

    scale = min(max_image_size / max(width, height), 1.0)
    scale = max(scale, min_image_size / min(width, height))
    new_width, new_height = apply_scale(width, height, scale)
    if new_width * new_height > max_pixels:
        scale = max_pixels / (new_width * new_height)
        new_width, new_height = apply_scale(new_width, new_height, scale)
    if max(new_width, new_height) > max_image_size:
        scale = max_image_size / max(new_width, new_height)
        new_width, new_height = apply_scale(new_width, new_height, scale)
    return (new_height, new_width)


def vendor_modules():
    """Load the bundled BAGEL model subtree and grouped-query attention compatibility."""
    source = source_directory("unirl") / "unirl"
    for name, path in (
        ("unirl", source),
        ("unirl.models", source / "models"),
        ("unirl.models.bagel", source / "models/bagel"),
    ):
        if name not in sys.modules:
            package = ModuleType(name)
            package.__path__ = [str(path)]
            package.__package__ = name
            sys.modules[name] = package
    prefix = "unirl.models.bagel.vendor"
    modules = {
        "bagel": importlib.import_module(prefix + ".modeling.bagel"),
        "ae": importlib.import_module(prefix + ".modeling.autoencoder"),
        "data": importlib.import_module(prefix + ".data.data_utils"),
        "transforms": importlib.import_module(prefix + ".data.transforms"),
        "qwen": importlib.import_module(prefix + ".modeling.qwen2"),
        "navit": importlib.import_module(prefix + ".modeling.bagel.qwen2_navit"),
        "siglip": importlib.import_module(prefix + ".modeling.bagel.siglip_navit"),
        "modeling_utils": importlib.import_module(prefix + ".modeling.bagel.modeling_utils"),
    }
    from .attention import install_bagel_flex_compatibility

    install_bagel_flex_compatibility(modules["navit"])
    return modules


def fsdp_wrap_classes() -> set[type]:
    modules = vendor_modules()
    return {
        modules["navit"].Qwen2MoTDecoderLayer,
        modules["siglip"].SiglipEncoderLayer,
        modules["siglip"].SiglipVisionTransformer,
        modules["modeling_utils"].MLPconnector,
        modules["modeling_utils"].TimestepEmbedder,
    }


def activation_checkpoint_classes() -> set[type]:
    modules = vendor_modules()
    return {
        modules["navit"].Qwen2MoTDecoderLayer,
        modules["siglip"].SiglipEncoderLayer,
        modules["modeling_utils"].MLPconnector,
    }


def packed_block_mask(
    sequence_length, sample_lens, split_lens, attn_modes, device, *, compile_mask=True
):
    """Create the native attention mask with lookup padding for 128-token blocks."""
    from torch.nn.attention.flex_attention import create_block_mask

    padding = -sequence_length % 128
    mask = vendor_modules()["data"].create_sparse_mask(
        list(sample_lens) + ([padding] if padding else []),
        list(split_lens) + ([padding] if padding else []),
        list(attn_modes) + (["causal"] if padding else []),
        device,
    )
    return create_block_mask(
        mask,
        B=1,
        H=1,
        Q_LEN=sequence_length,
        KV_LEN=sequence_length,
        device=device,
        BLOCK_SIZE=128,
        _compile=compile_mask,
    )


class PackedForward:
    """Packed response CE, same-vocabulary JSD, and latent velocity losses."""

    def forward(
        self,
        *,
        sequence_length,
        packed_text_ids,
        packed_text_indexes,
        sample_lens,
        packed_position_ids,
        split_lens,
        attn_modes,
        packed_vit_tokens=None,
        packed_vit_token_indexes=None,
        packed_vit_position_ids=None,
        vit_token_seqlens=None,
        packed_latent_state=None,
        packed_latent_position_ids=None,
        packed_vae_token_indexes=None,
        packed_sigmas=None,
        mse_loss_indexes=None,
        flow_target=None,
        ce_loss_indexes=None,
        packed_label_ids=None,
        objective="supervised",
        teacher_velocity=None,
        text_distillation_loss=None,
        teacher_target=None,
    ):
        if objective not in {"supervised", "distillation"}:
            raise ValueError(f"Unsupported packed objective: {objective}")
        if not self.language_model.training:
            raise RuntimeError(
                "Packed replay requires model.train(); use no_grad + frozen params for teachers"
            )
        if len(sample_lens) != 1:
            raise ValueError(
                "Packed loss is a single-record mean; accumulate records in the trainer"
            )
        text_embeds = self.language_model.model.embed_tokens(packed_text_ids)
        sequence = text_embeds.new_zeros((sequence_length, self.hidden_size))
        sequence[packed_text_indexes] = text_embeds
        attention_mask = packed_block_mask(
            sequence_length, sample_lens, split_lens, attn_modes, text_embeds.device
        )
        if packed_vit_tokens is not None:
            cu_seqlens = F.pad(vit_token_seqlens.cumsum(0), (1, 0)).to(torch.int32)
            vit = self.vit_model(
                packed_pixel_values=packed_vit_tokens,
                packed_flattened_position_ids=packed_vit_position_ids,
                cu_seqlens=cu_seqlens,
                max_seqlen=int(vit_token_seqlens.max().item()),
            )
            vit = self.connector(vit) + self.vit_pos_embed(packed_vit_position_ids)
            sequence[packed_vit_token_indexes] = vit.to(sequence.dtype)
        if packed_latent_state is not None:
            if packed_sigmas is None or packed_sigmas.numel() != packed_latent_state.shape[0]:
                raise ValueError("Explicit per-token sigma required for every latent")
            latent = (
                self.vae2llm(packed_latent_state)
                + self.time_embedder(packed_sigmas)
                + self.latent_pos_embed(packed_latent_position_ids)
            )
            sequence[packed_vae_token_indexes] = latent.to(sequence.dtype)
        und_indexes = packed_text_indexes
        if packed_vit_token_indexes is not None:
            und_indexes = torch.cat((und_indexes, packed_vit_token_indexes))
        gen_indexes = (
            packed_vae_token_indexes
            if packed_vae_token_indexes is not None
            else packed_text_indexes.new_empty((0,))
        )
        hidden = self.language_model(
            packed_sequence=sequence,
            sample_lens=sample_lens,
            packed_position_ids=packed_position_ids,
            attention_mask=attention_mask,
            packed_und_token_indexes=und_indexes,
            packed_gen_token_indexes=gen_indexes,
        )
        if ce_loss_indexes is not None:
            response_hidden = hidden[ce_loss_indexes]
            if objective == "supervised":
                loss = response_cross_entropy(
                    response_hidden,
                    packed_label_ids,
                    self.language_model.lm_head,
                    self.logits_chunk_size,
                )
            else:
                if text_distillation_loss is None or teacher_target is None:
                    raise ValueError(
                        "Text distillation requires a loss callable and a teacher target"
                    )
                loss = text_distillation_loss(
                    response_hidden, self.language_model.lm_head.weight, teacher_target
                )
        elif mse_loss_indexes is not None:
            velocity = self.llm2vae(hidden[mse_loss_indexes])
            target = flow_target if objective == "supervised" else teacher_velocity
            if target is None or target.shape != velocity.shape:
                raise ValueError(
                    "Flow target/teacher velocity must match target image latent shape"
                )
            if target.requires_grad:
                raise ValueError("Flow targets must be detached")
            loss = (velocity.float() - target.float()).square().mean()
        else:
            raise ValueError("Packed record has no response or target latent positions")
        return {"loss": loss}


@dataclass
class ModelBundle:
    model: nn.Module
    tokenizer: Any
    new_token_ids: dict[str, int]
    model_dir: str


def build_model(
    model_dir, *, init_device="cpu", dtype=torch.float32, load_weights=True, logits_chunk_size=64
) -> ModelBundle:
    """Construct a native BAGEL model with FP32 master weights or meta parameters."""
    from accelerate import init_empty_weights
    from safetensors import safe_open

    modules = vendor_modules()
    vendor, ae = (modules["bagel"], modules["ae"])
    logical_model_dir = Path(model_dir).resolve()
    model_dir = logical_model_dir
    if str(init_device) not in {"cpu", "meta"}:
        raise ValueError("Build on CPU or meta, then let FSDP own device placement")
    if str(init_device) == "meta" and load_weights:
        raise ValueError("Meta construction requires load_weights=False")
    llm_cfg = vendor.Qwen2Config.from_json_file(str(model_dir / "llm_config.json"))
    llm_cfg.qk_norm = True
    llm_cfg.tie_word_embeddings = False
    llm_cfg.layer_module = "Qwen2MoTDecoderLayer"
    llm_cfg.freeze_und = False
    vit_cfg = vendor.SiglipVisionConfig.from_json_file(str(model_dir / "vit_config.json"))
    vit_cfg.rope = False
    vit_cfg.num_hidden_layers -= 1
    vae_cfg = ae.AutoEncoderParams(
        resolution=256,
        in_channels=3,
        downsample=8,
        ch=128,
        out_ch=3,
        ch_mult=[1, 2, 4, 4],
        num_res_blocks=2,
        z_channels=16,
        scale_factor=0.3611,
        shift_factor=0.1159,
    )
    with safe_open(str(model_dir / "ema.safetensors"), framework="pt", device="cpu") as weights:
        position_count = weights.get_slice("latent_pos_embed.pos_embed").get_shape()[0]
    latent_side = math.isqrt(position_count)
    if latent_side**2 != position_count:
        raise ValueError("Invalid native latent position table")
    config = vendor.BagelConfig(
        visual_gen=True,
        visual_und=True,
        llm_config=llm_cfg,
        vit_config=vit_cfg,
        vae_config=vae_cfg,
        latent_patch_size=2,
        max_latent_size=latent_side,
        vit_max_num_patch_per_side=70,
        timestep_shift=1.0,
    )

    class BagelModel(PackedForward, vendor.Bagel):
        pass

    with init_empty_weights():
        language_model = vendor.Qwen2ForCausalLM(llm_cfg)
        vit_model = vendor.SiglipVisionModel(vit_cfg)
        model = BagelModel(language_model, vit_model, config)
        vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_cfg, meta=True)
    model.logits_chunk_size = int(logits_chunk_size)
    if load_weights:
        parameters = dict(model.named_parameters())
        with safe_open(str(model_dir / "ema.safetensors"), framework="pt", device="cpu") as weights:
            if set(parameters) != set(weights.keys()):
                raise RuntimeError(
                    f"Native checkpoint/model keys differ: missing={set(parameters) - set(weights.keys())}, unexpected={set(weights.keys()) - set(parameters)}"
                )
            for name, parameter in parameters.items():
                tensor = weights.get_tensor(name).to(dtype=dtype)
                if tensor.shape != parameter.shape:
                    raise RuntimeError(f"Native parameter shape mismatch: {name}")
                parent, _, leaf = name.rpartition(".")
                model.get_submodule(parent)._parameters[leaf] = nn.Parameter(
                    tensor, requires_grad=name not in FIXED_PARAMETERS
                )
    elif str(init_device) == "cpu":
        raise ValueError(
            "Uninitialized CPU parameters are unsafe; use meta for distributed construction"
        )
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name not in FIXED_PARAMETERS)
    if not load_weights:
        model.to(dtype=dtype)
    model.train()
    model.language_model.model.enable_taylorseer = False
    tokenizer = modules["qwen"].Qwen2Tokenizer.from_pretrained(
        str(model_dir), local_files_only=True
    )
    tokenizer, token_ids, added = modules["data"].add_special_tokens(tokenizer)
    if len(tokenizer) > llm_cfg.vocab_size:
        raise RuntimeError("Tokenizer requires an unsupported embedding resize")
    return ModelBundle(model, tokenizer, token_ids, str(logical_model_dir))


class BatchPreparer:
    """Pack one understanding, generation, or editing record for the native model."""

    def __init__(
        self,
        bundle,
        *,
        device,
        root_dir=PROJECT_ROOT,
        max_total_context=12288,
        max_target_tokens=8192,
        load_vae=True,
        flow_time_sampling="inference_grid",
        timestep_shift=None,
    ):
        self.device = torch.device(device)
        self.root_dir = Path(root_dir).resolve()
        self.model_dir = bundle.model_dir
        self.tokenizer, self.new_token_ids = (bundle.tokenizer, bundle.new_token_ids)
        self.max_total_context, self.max_target_tokens = (
            int(max_total_context),
            int(max_target_tokens),
        )
        if not 0 < self.max_target_tokens <= self.max_total_context <= 32768:
            raise ValueError("Require 0 < max_target_tokens <= max_total_context <= 32768")
        if flow_time_sampling not in {"continuous", "inference_grid"}:
            raise ValueError("flow_time_sampling must be continuous or inference_grid")
        if flow_time_sampling == "inference_grid" and timestep_shift is not None:
            raise ValueError("inference_grid already uses the rollout shift; omit timestep_shift")
        self.flow_time_sampling = flow_time_sampling
        self.timestep_shift = float(
            timestep_shift
            if timestep_shift is not None
            else getattr(bundle.model.config, "timestep_shift", 1.0)
        )
        if self.timestep_shift <= 0:
            raise ValueError("timestep_shift must be positive")
        config = bundle.model.config
        self.vit_patch_size = config.vit_config.patch_size
        self.vit_max_side = config.vit_max_num_patch_per_side
        self.latent_patch_size = config.latent_patch_size
        self.latent_downsample = config.vae_config.downsample * self.latent_patch_size
        self.latent_channel = config.vae_config.z_channels
        self.latent_max_side = config.max_latent_size
        modules = vendor_modules()
        self.data_utils = modules["data"]
        self.get_positions = (
            self.data_utils.get_flattened_position_ids_interpolate
            if config.interpolate_pos
            else self.data_utils.get_flattened_position_ids_extrapolate
        )
        self.vit_transform = modules["transforms"].ImageTransform(**official_vlm_transform_args())
        edit_args = dict(official_image_transform_args()["unified_edit_vit"])
        edit_args.setdefault("max_pixels", DEFAULT_IMAGE_TRANSFORM_MAX_PIXELS)
        self.edit_vit_transform = modules["transforms"].ImageTransform(**edit_args)
        vae_args = dict(official_image_transform_args()["t2i_pretrain"])
        vae_args.setdefault("max_pixels", DEFAULT_IMAGE_TRANSFORM_MAX_PIXELS)
        self.vae_transform = modules["transforms"].ImageTransform(**vae_args)
        self.vae = None
        if load_vae:
            self.load_vae()

    def image_shape_for(self, row):
        if row["task"] == "U":
            return None
        if row["task"] not in {"G", "E"}:
            raise ValueError(f"Unknown task: {row['task']}")
        refs = row.get("reference_image_refs") or []
        if refs:
            if len(refs) != 1:
                raise ValueError("Image training expects a single target image")
            return self._geometry_for(refs[0], row["task"])
        if "height" in row or "width" in row:
            shape = (int(row.get("height", 1024)), int(row.get("width", 1024)))
        elif row["task"] == "E":
            return self.source_image_shape_for(row)
        else:
            shape = (1024, 1024)
        if min(shape) <= 0 or any((side % self.latent_downsample for side in shape)):
            raise ValueError(
                f"Image dimensions must be positive multiples of {self.latent_downsample}"
            )
        if max(shape) // self.latent_downsample > self.latent_max_side:
            raise ValueError("Requested image exceeds the learned position table")
        return shape

    def source_image_shape_for(self, row):
        refs = row.get("input_image_refs") or []
        if row["task"] != "E" or len(refs) != 1:
            raise ValueError("Editing expects one source image")
        return self._geometry_for(refs[0], "E")

    def _geometry_for(self, reference, task):
        args = dict(
            official_image_transform_args()["t2i_pretrain" if task == "G" else "unified_edit"]
        )
        args.setdefault("max_pixels", DEFAULT_IMAGE_TRANSFORM_MAX_PIXELS)
        width, height = self.read_image(reference).size
        shape = dynamic_image_shape(width, height, **args)
        if max(shape) // self.latent_downsample > self.latent_max_side:
            raise ValueError("Image exceeds the learned position table")
        return shape

    def packed_latent_shape_for(self, row_or_task):
        shape = self.image_shape_for(row_or_task)
        if shape is None:
            raise ValueError("U has no target flow state")
        return (
            shape[0] // self.latent_downsample * (shape[1] // self.latent_downsample),
            self.latent_patch_size**2 * self.latent_channel,
        )

    def supervised_u_target(self, row):
        text = row.get("reference_text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Supervised U requires a nonempty complete target")
        target_ids = self.tokenizer.encode(text, add_special_tokens=False)
        if not target_ids or target_ids[-1] != self.new_token_ids["eos_token_id"]:
            target_ids.append(self.new_token_ids["eos_token_id"])
        return (text, target_ids)

    def vit_transform_for(self, row_or_task):
        task = row_or_task["task"] if isinstance(row_or_task, dict) else row_or_task
        return self.edit_vit_transform if task == "E" else self.vit_transform

    def load_vae(self):
        if self.vae is None:
            self.vae, _ = vendor_modules()["ae"].load_ae(
                str(Path(self.model_dir) / "ae.safetensors")
            )
            self.vae.eval().requires_grad_(False).to(device=self.device, dtype=torch.float32)
            self.vae.reg.sample = False
        return self.vae

    def read_image(self, reference):
        """Resolve a record image, apply its orientation, and composite alpha on white."""
        if isinstance(reference, Image.Image):
            return self.data_utils.pil_img2rgb(oriented(reference))
        if isinstance(reference, dict):
            reference = reference.get("path") or reference.get("local_path")
        path = Path(reference) if Path(reference).is_absolute() else self.root_dir / reference
        with Image.open(path) as image:
            return self.data_utils.pil_img2rgb(oriented(image))

    @torch.no_grad()
    def encode_image(self, image, *, image_shape):
        return self.encode_images([image], image_shapes=[image_shape])[0]

    @torch.no_grad()
    def encode_images(self, images, *, image_shapes):
        """Pad normalized images together, encode in FP32, crop, then pack 2x2 latents."""
        if not images or len(images) != len(image_shapes):
            raise ValueError("Codec needs nonempty, aligned images and image_shapes")
        tensors, shapes = ([], [])
        for image, image_shape in zip(images, image_shapes):
            height, width = (int(image_shape[0]), int(image_shape[1]))
            stride = self.vae_transform.stride
            if height <= 0 or width <= 0 or height % stride or width % stride:
                raise ValueError(
                    f"Codec dimensions {(height, width)} must be positive multiples of {stride}"
                )
            if max(height, width) // self.latent_downsample > self.latent_max_side:
                raise ValueError(
                    f"Codec dimensions {(height, width)} exceed the native latent table"
                )
            pixels = self.vae_transform(image).to(dtype=torch.float32)
            if tuple(pixels.shape) != (3, height, width):
                raise ValueError(
                    f"Official VAE transform produced {tuple(pixels.shape)}, expected {(3, height, width)}"
                )
            tensors.append(pixels)
            shapes.append((height, width))
        max_height = max((height for height, _ in shapes))
        max_width = max((width for _, width in shapes))
        pixels = torch.zeros(
            (len(tensors), 3, max_height, max_width), device=self.device, dtype=torch.float32
        )
        for index, (tensor, (height, width)) in enumerate(zip(tensors, shapes)):
            pixels[index, :, :height, :width] = tensor.to(device=self.device)
        vae = self.load_vae()
        with torch.autocast(self.device.type, enabled=False):
            encoded = vae.encode(pixels)
        p, c = (self.latent_patch_size, self.latent_channel)
        ae_downsample = self.latent_downsample // p
        expected = (len(images), c, max_height // ae_downsample, max_width // ae_downsample)
        if tuple(encoded.shape) != expected or encoded.dtype != torch.float32:
            raise ValueError(
                f"Frozen FP32 VAE returned {tuple(encoded.shape)}/{encoded.dtype}, expected {expected}/float32"
            )
        packed = []
        for spatial, (height, width) in zip(encoded, shapes):
            spatial = spatial[:, : height // ae_downsample, : width // ae_downsample]
            h, w = (height // self.latent_downsample, width // self.latent_downsample)
            packed.append(
                torch.einsum("chpwq->hwpqc", spatial.reshape(c, h, p, w, p)).reshape(
                    h * w, p * p * c
                )
            )
        return packed

    def prepare_record(self, row, seed=0, *, response_ids=None, flow_state=None, flow_sigma=None):
        """Build supervised targets or replay supplied response tokens/image states."""
        task = row["task"]
        if task not in {"U", "G", "E"}:
            raise ValueError(f"Unsupported task: {task}")
        if (flow_state is None) != (flow_sigma is None):
            raise ValueError("Supply flow_state and flow_sigma together")
        if task == "U" and flow_state is not None or (task != "U" and response_ids is not None):
            raise ValueError("Response tokens belong to U; image states belong to G/E")
        image_shape = self.image_shape_for(row)
        values = {
            "packed_text_ids": [],
            "packed_text_indexes": [],
            "packed_position_ids": [],
            "split_lens": [],
            "attn_modes": [],
            "packed_vit_token_indexes": [],
            "vit_token_seqlens": [],
            "packed_vae_token_indexes": [],
        }
        vit_patches, vit_positions, latent_states, latent_positions, sigmas = ([], [], [], [], [])
        cursor, rope = (0, 0)
        token_ids = self.new_token_ids
        response_indexes, labels, mse_indexes, flow_target = (None, None, None, None)
        target_sigma = None

        def add_text(ids):
            nonlocal cursor, rope
            values["packed_text_ids"].extend(ids)
            values["packed_text_indexes"].extend(range(cursor, cursor + len(ids)))
            values["packed_position_ids"].extend(range(rope, rope + len(ids)))
            values["split_lens"].append(len(ids))
            values["attn_modes"].append("causal")
            cursor += len(ids)
            rope += len(ids)

        def add_image(n, kind, mode):
            nonlocal cursor, rope
            values["packed_text_ids"].extend(
                [token_ids["start_of_image"], token_ids["end_of_image"]]
            )
            values["packed_text_indexes"].extend([cursor, cursor + n + 1])
            indexes = list(range(cursor + 1, cursor + n + 1))
            values[f"packed_{kind}_token_indexes"].extend(indexes)
            values["packed_position_ids"].extend([rope] * (n + 2))
            values["split_lens"].append(n + 2)
            values["attn_modes"].append(mode)
            cursor += n + 2
            rope += 1
            return indexes

        source_images = row.get("input_image_refs", [])
        if task in {"U", "E"} and len(source_images) != 1:
            raise ValueError(f"{task} expects one materialized source image")
        if task == "G" and source_images:
            raise ValueError("G must be text conditioned only")
        decoded_sources = [self.read_image(ref) for ref in source_images]
        source_latent, clean = (None, None)
        source_shape = self.source_image_shape_for(row) if task == "E" else None
        if task == "E" and flow_state is None:
            target_images = row.get("reference_image_refs", [])
            if len(target_images) != 1:
                raise ValueError("Supervised image tasks require exactly one target image")
            source_latent, clean = self.encode_images(
                [decoded_sources[0], self.read_image(target_images[0])],
                image_shapes=[source_shape, image_shape],
            )
        vit_transform = self.vit_transform_for(task)
        for image in decoded_sources:
            if task == "E":
                if flow_state is not None:
                    source_latent = self.encode_image(image, image_shape=source_shape)
                latent_states.append(source_latent)
                latent_positions.append(
                    self.get_positions(
                        *source_shape, self.latent_downsample, self.latent_max_side
                    )
                )
                sigmas.append(
                    torch.zeros(source_latent.shape[0], device=self.device, dtype=torch.float32)
                )
                add_image(source_latent.shape[0], "vae", "full")
            pixels = vit_transform(image)
            patches = self.data_utils.patchify(pixels, self.vit_patch_size)
            vit_patches.append(patches)
            vit_positions.append(
                self.get_positions(
                    pixels.shape[1], pixels.shape[2], self.vit_patch_size, self.vit_max_side
                )
            )
            values["vit_token_seqlens"].append(patches.shape[0])
            add_image(patches.shape[0], "vit", "full")
        prompt_ids = self.tokenizer.encode(str(row["prompt"]), add_special_tokens=False)
        add_text([token_ids["bos_token_id"], *prompt_ids, token_ids["eos_token_id"]])
        if task == "U":
            if response_ids is None:
                text, target_ids = self.supervised_u_target(row)
            else:
                target_ids = torch.as_tensor(response_ids).detach().cpu().reshape(-1).tolist()
            if not 1 <= len(target_ids) <= self.max_target_tokens:
                raise ValueError(f"Response has {len(target_ids)} tokens; no truncation permitted")
            if token_ids["eos_token_id"] in target_ids[:-1]:
                raise ValueError("Response contains tokens after EOS")
            response_indexes = list(range(cursor, cursor + len(target_ids)))
            add_text([token_ids["bos_token_id"], *target_ids[:-1]])
            labels = torch.tensor(target_ids, dtype=torch.long, device=self.device)
        else:
            if flow_state is None:
                target_images = row.get("reference_image_refs", [])
                if len(target_images) != 1:
                    raise ValueError("Supervised image tasks require exactly one target image")
                if clean is None:
                    clean = self.encode_image(
                        self.read_image(target_images[0]), image_shape=image_shape
                    )
                generator = torch.Generator(device=self.device).manual_seed(int(seed))
                noise = torch.randn(
                    clean.shape, generator=generator, device=self.device, dtype=torch.float32
                )
                sigma_generator = torch.Generator(device=self.device).manual_seed(
                    int(seed) ^ SIGMA_STREAM_OFFSET
                )
                if self.flow_time_sampling == "inference_grid":
                    nodes = reachable_sigma_grid(device=self.device)
                    index = torch.randint(
                        nodes.numel(), (), generator=sigma_generator, device=self.device
                    )
                    target_sigma = nodes[index]
                else:
                    target_sigma = apply_timestep_shift(
                        torch.randn(
                            (), generator=sigma_generator, device=self.device, dtype=torch.float32
                        ).sigmoid(),
                        self.timestep_shift,
                    )
                state = (1.0 - target_sigma) * clean + target_sigma * noise
                flow_target = (noise - clean).detach()
            else:
                state = torch.as_tensor(
                    flow_state, device=self.device, dtype=torch.float32
                ).detach()
                target_sigma = torch.as_tensor(
                    flow_sigma, device=self.device, dtype=torch.float32
                ).detach()
                if target_sigma.numel() != 1 or not 0.0 <= float(target_sigma) <= 1.0:
                    raise ValueError("Explicit sigma must be a scalar in [0,1]")
            expected = self.packed_latent_shape_for(row)
            if state.shape != expected:
                raise ValueError(
                    f"Expected {image_shape} flow state shape {expected}, got {tuple(state.shape)}"
                )
            latent_states.append(state)
            latent_positions.append(
                self.get_positions(*image_shape, self.latent_downsample, self.latent_max_side)
            )
            sigmas.append(target_sigma.expand(state.shape[0]))
            mse_indexes = add_image(state.shape[0], "vae", "noise")
        if cursor > self.max_total_context:
            raise ValueError(
                f"Full record has {cursor} packed tokens > {self.max_total_context}; no truncation permitted"
            )
        result = {
            "sequence_length": cursor,
            "sample_lens": [cursor],
            "split_lens": values["split_lens"],
            "attn_modes": values["attn_modes"],
        }
        for key in ("packed_text_ids", "packed_text_indexes", "packed_position_ids"):
            result[key] = torch.tensor(values[key], device=self.device, dtype=torch.long)
        if vit_patches:
            result.update(
                packed_vit_tokens=torch.cat(vit_patches).to(self.device),
                packed_vit_position_ids=torch.cat(vit_positions).to(self.device),
                packed_vit_token_indexes=torch.tensor(
                    values["packed_vit_token_indexes"], device=self.device
                ),
                vit_token_seqlens=torch.tensor(
                    values["vit_token_seqlens"], device=self.device, dtype=torch.int32
                ),
            )
        if latent_states:
            result.update(
                packed_latent_state=torch.cat(latent_states).detach(),
                packed_latent_position_ids=torch.cat(latent_positions).to(self.device),
                packed_vae_token_indexes=torch.tensor(
                    values["packed_vae_token_indexes"], device=self.device
                ),
                packed_sigmas=torch.cat(sigmas).detach(),
            )
        if labels is not None:
            result.update(
                packed_label_ids=labels,
                ce_loss_indexes=torch.tensor(response_indexes, device=self.device),
            )
        if mse_indexes is not None:
            result.update(
                mse_loss_indexes=torch.tensor(mse_indexes, device=self.device),
                flow_target=flow_target,
            )
        return result
