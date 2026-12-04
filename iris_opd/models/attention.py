"""BAGEL attention compatibility and deterministic vision-attention backward."""

from __future__ import annotations
from functools import wraps

PATCH_VERSION = "explicit_non_power_of_two_gqa_kv_repeat_v1"


def _power_of_two(value):
    return value > 0 and value & value - 1 == 0


def compatible_flex_attention(compiled_flex):
    if getattr(compiled_flex, "_iris_opd_gqa_compatibility", None) == PATCH_VERSION:
        return compiled_flex

    @wraps(compiled_flex)
    def attention(
        query,
        key,
        value,
        score_mod=None,
        block_mask=None,
        scale=None,
        enable_gqa=False,
        return_lse=False,
        kernel_options=None,
    ):
        if enable_gqa:
            query_heads, key_heads, value_heads = (query.shape[-3], key.shape[-3], value.shape[-3])
            if (
                key_heads <= 0
                or value_heads <= 0
                or query_heads % key_heads
                or query_heads % value_heads
            ):
                raise ValueError("GQA query heads must be divisible by both key and value heads")
            key_groups, value_groups = (query_heads // key_heads, query_heads // value_heads)
            if not _power_of_two(key_groups) or not _power_of_two(value_groups):
                key = key.repeat_interleave(key_groups, dim=-3)
                value = value.repeat_interleave(value_groups, dim=-3)
                enable_gqa = False
        # Keep the compiled sequence dimensions stable across record lengths.
        from torch._dynamo import mark_dynamic
        for tensor in (query, key, value):
            mark_dynamic(tensor, tensor.ndim - 2)
        return compiled_flex(
            query,
            key,
            value,
            score_mod=score_mod,
            block_mask=block_mask,
            scale=scale,
            enable_gqa=enable_gqa,
            return_lse=return_lse,
            kernel_options=kernel_options,
        )

    attention._iris_opd_gqa_compatibility = PATCH_VERSION
    attention._iris_opd_original_compiled_flex = compiled_flex
    return attention


def install_bagel_flex_compatibility(navit_module):
    navit_module.flex_attention = compatible_flex_attention(navit_module.flex_attention)
    return navit_module.flex_attention


def configure_vision_attention(siglip_module, deterministic=False):
    """Select deterministic SigLIP backward without changing other attention modules."""
    import torch

    current = siglip_module.flash_attn_varlen_func
    original = getattr(current, "_iris_opd_siglip_original", current)
    if not deterministic:
        siglip_module.flash_attn_varlen_func = original
        return original
    if current is not original:
        return current

    @wraps(original)
    def attention(*args, **kwargs):
        if torch.is_grad_enabled():
            kwargs["deterministic"] = True
        return original(*args, **kwargs)

    attention._iris_opd_siglip_original = original
    siglip_module.flash_attn_varlen_func = attention
    return attention
