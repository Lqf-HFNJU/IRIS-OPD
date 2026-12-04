"""FlashAttention kernel used by the bundled BAGEL attention layers."""

from flash_attn import flash_attn_varlen_func

__all__ = ["flash_attn_varlen_func"]
