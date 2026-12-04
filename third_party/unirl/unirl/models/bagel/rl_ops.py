# Derived from Tencent-Hunyuan/UniRL; see third_party/unirl/LICENSE.
# SPDX-License-Identifier: Apache-2.0
"""BAGEL KV prefill and velocity prediction for detached student rollouts."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any, Callable, Dict

import torch


def disable_inference_cache(model: Any) -> None:
    """Turn off the TaylorSeer cache for deterministic student rollouts."""
    try:
        model.language_model.model.enable_taylorseer = False
    except AttributeError:
        pass


def _raw(fn: Callable) -> Callable:
    """Undecorated form of a vendored ``@torch.no_grad`` method (via ``__wrapped__``)."""
    return getattr(fn, "__wrapped__", fn)


def _raw_forward_flow(model: Any):
    """The undecorated ``Bagel._forward_flow`` (bypasses upstream ``@torch.no_grad``)."""
    return _raw(type(model)._forward_flow)


def forward_flow(model: Any, **kwargs: Any) -> Any:
    """Velocity prediction via the bundled ``Bagel._forward_flow``."""
    lm = model.language_model
    was_training = lm.training
    grad_enabled = torch.is_grad_enabled()
    if was_training:
        lm.eval()
    try:
        return _raw_forward_flow(model)(model, **kwargs)
    finally:
        if was_training and not grad_enabled:
            lm.train()


def init_und_context(model: Any) -> Dict[str, Any]:
    """Fresh empty KV context ``{kv_lens, ropes, past_key_values}`` (navit bs=1)."""
    lm_model = model.language_model.model
    num_layers = int(model.config.llm_config.num_hidden_layers)
    cache_cls = getattr(sys.modules[type(lm_model).__module__], "NaiveCache", None)
    if cache_cls is None:
        raise RuntimeError(
            f"bagel.rl_ops.init_und_context: module {type(lm_model).__module__!r} exports no "
            "NaiveCache for the per-layer key/value state."
        )
    return {"kv_lens": [0], "ropes": [0], "past_key_values": cache_cls(num_layers)}


def _to_device(d: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    """Move every tensor value onto ``device`` (non-tensors pass through)."""
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in d.items()}


def _encode_vae_posterior_mean(vae: Any, x: torch.Tensor) -> torch.Tensor:
    """Encode with the deterministic posterior mean, never a Gaussian draw."""
    reg = getattr(vae, "reg", None)
    if reg is None or not hasattr(reg, "chunk_dim"):
        raise RuntimeError("BAGEL VAE has no compatible diagonal-Gaussian regulator.")
    encoded = vae.encoder(x)
    mean, _ = torch.chunk(encoded, 2, dim=int(reg.chunk_dim))
    return vae.scale_factor * (mean - vae.shift_factor)


def update_context_text(
    bundle: Any,
    text: str,
    ctx: Dict[str, Any],
    *,
    differentiable: bool = False,
) -> Dict[str, Any]:
    """Prefill text, optionally bypassing the vendor's inference-only decorator."""
    bagel = bundle.model
    generation_input, kv_lens, ropes = bagel.prepare_prompts(
        curr_kvlens=ctx["kv_lens"],
        curr_rope=ctx["ropes"],
        prompts=[text],
        tokenizer=bundle.tokenizer,
        new_token_ids=bundle.new_token_ids,
    )
    generation_input = _to_device(generation_input, torch.device(bundle.device))
    update = (
        _raw(type(bagel).forward_cache_update_text)
        if differentiable
        else bagel.forward_cache_update_text
    )
    past = (
        update(bagel, ctx["past_key_values"], **generation_input)
        if differentiable
        else update(ctx["past_key_values"], **generation_input)
    )
    return {"kv_lens": kv_lens, "ropes": ropes, "past_key_values": past}


def update_context_image(
    bundle: Any,
    image: Any,
    ctx: Dict[str, Any],
    *,
    vae: bool,
    vit: bool,
    differentiable: bool = False,
) -> Dict[str, Any]:
    """Prefill a resized image into the VAE and/or ViT KV branches."""
    bagel = bundle.model
    device = torch.device(bundle.device)
    if vae:
        gi, kv_lens, ropes = bagel.prepare_vae_images(
            curr_kvlens=ctx["kv_lens"],
            curr_rope=ctx["ropes"],
            images=[image],
            transforms=bundle.vae_transform,
            new_token_ids=bundle.new_token_ids,
        )
        gi = _to_device(gi, device)
        # Match VAE encoder inputs and the latent projection dtype.
        vae_mod, proj = bundle.vae, bagel.vae2llm
        vae_dtype = next(vae_mod.parameters()).dtype
        projection_dtype = next(proj.parameters()).dtype

        def _vae_encode(x: torch.Tensor) -> torch.Tensor:
            return _encode_vae_posterior_mean(vae_mod, x.to(dtype=vae_dtype)).to(
                dtype=projection_dtype
            )

        update_vae = (
            _raw(type(bagel).forward_cache_update_vae)
            if differentiable
            else bagel.forward_cache_update_vae
        )
        vae_proxy = SimpleNamespace(encode=_vae_encode)
        past = (
            update_vae(bagel, vae_proxy, ctx["past_key_values"], **gi)
            if differentiable
            else update_vae(vae_proxy, ctx["past_key_values"], **gi)
        )
        ctx = {"kv_lens": kv_lens, "ropes": ropes, "past_key_values": past}
    if vit:
        gi, kv_lens, ropes = bagel.prepare_vit_images(
            curr_kvlens=ctx["kv_lens"],
            curr_rope=ctx["ropes"],
            images=[image],
            transforms=bundle.vit_transform,
            new_token_ids=bundle.new_token_ids,
        )
        gi = _to_device(gi, device)
        update_vit = (
            _raw(type(bagel).forward_cache_update_vit)
            if differentiable
            else bagel.forward_cache_update_vit
        )
        past = (
            update_vit(bagel, ctx["past_key_values"], **gi)
            if differentiable
            else update_vit(ctx["past_key_values"], **gi)
        )
        ctx = {"kv_lens": kv_lens, "ropes": ropes, "past_key_values": past}
    return ctx
