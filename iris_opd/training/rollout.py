"""Detached student rollouts and fixed-target states for distillation."""

from __future__ import annotations
from contextlib import nullcontext
from dataclasses import dataclass
import importlib
from pathlib import Path
from types import SimpleNamespace
import torch
from ..models.bagel import build_model, vendor_modules
from ..losses import ROLLOUT_GRID_STEPS, ROLLOUT_GRID_SHIFT, sigma_grid, euler_step


def materialize_inference_model(
    model_dir,
    *,
    state=None,
    checkpoint_path=None,
    device="cpu",
    existing_model=None,
    logits_chunk_size=64,
):
    """Create or refresh an independent frozen BF16 model from CPU weights."""
    if (state is None) == (checkpoint_path is None):
        raise ValueError("Provide exactly one state dictionary or checkpoint path")
    if existing_model is None:
        existing_model = build_model(
            model_dir,
            init_device="meta",
            dtype=torch.bfloat16,
            load_weights=False,
            logits_chunk_size=logits_chunk_size,
        ).model
    if any(("FullySharded" in type(m).__name__ for m in existing_model.modules())):
        raise ValueError("Rollouts require an independent, unsharded model")
    if checkpoint_path is not None:
        from safetensors import safe_open

        path = Path(checkpoint_path)
        if path.is_dir():
            path = path / "ema.safetensors"
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            state = {name: handle.get_tensor(name) for name in handle.keys()}
    if any((value.device.type != "cpu" for value in state.values())):
        raise ValueError("Inference snapshots must be CPU tensors")
    state = {
        name: (
            value.detach().to(torch.bfloat16).clone()
            if value.is_floating_point()
            else value.detach().clone()
        )
        for name, value in state.items()
    }
    existing_model.load_state_dict(state, strict=True, assign=True)
    existing_model.requires_grad_(False).eval().to(device=device, dtype=torch.bfloat16)
    existing_model.language_model.model.enable_taylorseer = False
    return existing_model


@dataclass
class Trajectory:
    response_ids: torch.Tensor | None = None
    state: torch.Tensor | None = None
    sigma: float | None = None


class _FP32VAEEncoderProxy:

    def __init__(self, vae):
        self._vae = vae

    def __getattr__(self, name):
        return getattr(self._vae, name)

    def encoder(self, pixels):
        with torch.autocast(pixels.device.type, enabled=False):
            return self._vae.encoder(pixels.float())


class RolloutEngine:

    def __init__(self, model, bundle, preparer):
        self.model, self.tokenizer = (model, bundle.tokenizer)
        self.new_token_ids = bundle.new_token_ids
        self.device, self.preparer = (preparer.device, preparer)
        self.vae = preparer.vae
        self.vae_transform, self.vit_transform = (preparer.vae_transform, preparer.vit_transform)
        self._read_image = preparer.read_image
        self.rl_ops = None
        if model is None:
            return
        if any((p.requires_grad for p in model.parameters())):
            raise ValueError("Rollout model must be fully frozen")
        if any(("FullySharded" in type(m).__name__ for m in model.modules())):
            raise ValueError("Rollouts require an independent unsharded model")
        vendor_modules()
        self.rl_ops = importlib.import_module("unirl.models.bagel.rl_ops")
        self.model.eval()
        self.rl_ops.disable_inference_cache(self.model)

    def _context(self, row, *, differentiable=False):
        if differentiable:
            raise ValueError(
                "Behavior inference is detached; learner replay owns context gradients"
            )
        context = self.rl_ops.init_und_context(self.model)
        refs = row.get("input_image_refs", [])
        if row["task"] in {"U", "E"} and len(refs) != 1 or (row["task"] == "G" and refs):
            raise ValueError("Native inference requires one U/E source and no G source")
        image_bundle = SimpleNamespace(
            model=self.model,
            device=self.device,
            vae=_FP32VAEEncoderProxy(self.vae) if self.vae is not None else None,
            vit_transform=self.preparer.vit_transform_for(row),
            new_token_ids=self.new_token_ids,
            vae_transform=self.vae_transform,
        )
        for ref in refs:
            image = self._read_image(ref)
            if row["task"] == "E":
                from PIL import Image

                source_shape = self.preparer.source_image_shape_for(row)
                context = self.rl_ops.update_context_image(
                    image_bundle,
                    image.resize(source_shape[::-1], Image.Resampling.BICUBIC),
                    context,
                    vae=True,
                    vit=False,
                    differentiable=False,
                )
                context = self.rl_ops.update_context_image(
                    image_bundle, image, context, vae=False, vit=True, differentiable=False
                )
                continue
            context = self.rl_ops.update_context_image(
                image_bundle, image, context, vae=False, vit=True, differentiable=False
            )
        return self.rl_ops.update_context_text(
            self, str(row["prompt"]), context, differentiable=False
        )

    def _flow_kwargs(self, context, row):
        inputs = self.model.prepare_vae_latent(
            curr_kvlens=context["kv_lens"],
            curr_rope=context["ropes"],
            image_sizes=[self.preparer.image_shape_for(row)],
            new_token_ids=self.new_token_ids,
        )
        inputs.pop("packed_init_noises")
        inputs = {
            key: value.to(self.device) if isinstance(value, torch.Tensor) else value
            for key, value in inputs.items()
        }
        inputs.update(
            past_key_values=context["past_key_values"],
            cfg_text_scale=1.0,
            cfg_img_scale=1.0,
            cfg_renorm_min=0.0,
            cfg_renorm_type="global",
        )
        return inputs

    def _autocast(self):
        return (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if self.device.type == "cuda"
            else nullcontext()
        )

    @torch.no_grad()
    def sample_text(self, row, *, seed, max_new_tokens, greedy=False):
        context = self._context(row, differentiable=False)
        lm = self.model.language_model
        kv, pos = (context["kv_lens"][0], context["ropes"][0])
        if kv + max_new_tokens > self.preparer.max_total_context:
            raise ValueError(
                f"Rollout condition {kv} + cap {max_new_tokens} exceeds total context; no silent cap reduction"
            )
        generator = torch.Generator(device=self.device).manual_seed(int(seed))
        current = torch.tensor([self.new_token_ids["bos_token_id"]], device=self.device)
        cache = context["past_key_values"]
        tokens = []
        indices = torch.arange(kv + max_new_tokens, device=self.device)
        positions = torch.arange(pos, pos + max_new_tokens, device=self.device)
        one = torch.ones(1, device=self.device, dtype=torch.int32)
        for step in range(max_new_tokens):
            output = lm.forward_inference(
                packed_query_sequence=lm.model.embed_tokens(current),
                query_lens=one,
                packed_query_position_ids=positions[step : step + 1],
                packed_query_indexes=indices[kv + step : kv + step + 1],
                past_key_values=cache,
                key_values_lens=torch.tensor([kv + step], device=self.device, dtype=torch.int32),
                packed_key_value_indexes=indices[: kv + step],
                update_past_key_values=True,
                is_causal=True,
                mode="und",
            )
            cache = output.past_key_values
            logits = lm.lm_head(output.packed_query_sequence).float()
            current = (
                logits.argmax(-1)
                if greedy
                else torch.multinomial(logits.softmax(-1), 1, generator=generator).reshape(1)
            )
            token = int(current.item())
            tokens.append(token)
            if token == self.new_token_ids["eos_token_id"]:
                break
        return torch.tensor(tokens, dtype=torch.long)

    def _velocity(self, state, sigma, flow_kwargs):
        times = torch.full((state.shape[0],), float(sigma), device=self.device, dtype=torch.float32)
        return self.rl_ops.forward_flow(
            self.model, x_t=state.to(torch.bfloat16), timestep=times, **flow_kwargs
        )

    @torch.no_grad()
    def sample(self, row, *, seed, query_seed, max_new_tokens=8192, greedy=False):
        if self.model is None:
            raise ValueError("Student rollouts require a frozen model")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        self.model.eval()
        result = Trajectory()
        with self._autocast():
            if row["task"] == "U":
                result.response_ids = self.sample_text(
                    row, seed=seed, max_new_tokens=max_new_tokens, greedy=greedy
                )
            elif row["task"] in {"G", "E"}:
                if row["task"] == "E" and self.vae is None:
                    self.vae = self.preparer.load_vae()
                query_generator = torch.Generator().manual_seed(int(query_seed))
                selected = int(torch.randint(ROLLOUT_GRID_STEPS, (), generator=query_generator))
                generator = torch.Generator(device=self.device).manual_seed(int(seed))
                shape = self.preparer.packed_latent_shape_for(row)
                state = torch.randn(
                    shape, device=self.device, dtype=torch.float32, generator=generator
                )
                grid = sigma_grid(
                    steps=ROLLOUT_GRID_STEPS, shift=ROLLOUT_GRID_SHIFT, device=self.device
                )
                context = self._context(row, differentiable=False)
                if context["kv_lens"][0] + shape[0] + 2 > self.preparer.max_total_context:
                    raise ValueError("Image context exceeds max_total_context")
                kwargs = self._flow_kwargs(context, row)
                for step in range(selected):
                    state = euler_step(
                        state, self._velocity(state, grid[step], kwargs), grid[step], grid[step + 1]
                    )
                if not bool(torch.isfinite(state).all()):
                    raise FloatingPointError("Rollout contains non-finite image states")
                result.state = state.detach().cpu()
                result.sigma = float(grid[selected])
            else:
                raise ValueError(f"Unsupported task: {row['task']}")
        return result

    @torch.no_grad()
    def from_target(self, row, *, seed, query_seed):
        result = Trajectory()
        if row["task"] == "U":
            _, target_ids = self.preparer.supervised_u_target(row)
            if len(target_ids) > self.preparer.max_target_tokens:
                raise ValueError("Target exceeds max_target_tokens")
            result.response_ids = torch.tensor(target_ids, dtype=torch.long)
        elif row["task"] in {"G", "E"}:
            refs = row.get("reference_image_refs") or []
            if len(refs) != 1:
                raise ValueError("Target-based KD requires one target image")
            clean = self.preparer.encode_image(
                self.preparer.read_image(refs[0]), image_shape=self.preparer.image_shape_for(row)
            ).float()
            shape = self.preparer.packed_latent_shape_for(row)
            if tuple(clean.shape) != shape:
                raise ValueError("Target latent shape disagrees with image geometry")
            query_generator = torch.Generator().manual_seed(int(query_seed))
            selected = int(torch.randint(ROLLOUT_GRID_STEPS, (), generator=query_generator))
            generator = torch.Generator(device=self.device).manual_seed(int(seed))
            noise = torch.randn(shape, device=self.device, dtype=torch.float32, generator=generator)
            grid = sigma_grid(
                steps=ROLLOUT_GRID_STEPS, shift=ROLLOUT_GRID_SHIFT, device=self.device
            )
            sigma = grid[selected]
            state = (1.0 - sigma) * clean.to(self.device) + sigma * noise
            if not bool(torch.isfinite(state).all()):
                raise FloatingPointError("Target-based KD contains non-finite states")
            result.state = state.detach().cpu()
            result.sigma = float(sigma)
        else:
            raise ValueError(f"Unsupported task: {row['task']}")
        return result
