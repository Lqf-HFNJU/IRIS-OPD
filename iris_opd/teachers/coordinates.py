"""Conversions between BAGEL packed states and the image teachers' latent layouts."""
from __future__ import annotations

import math
import torch

LATENT_DOWNSAMPLE = 16
PACKED_WIDTH = 64


def validate_state(state, sigma, image_shape):
    """Check the detached FP32 state and its explicit (height, width) geometry."""
    if not isinstance(image_shape, (tuple, list)) or len(image_shape) != 2:
        raise ValueError("image_shape must contain height and width")
    if any(type(v) is not int or v <= 0 or v % LATENT_DOWNSAMPLE for v in image_shape):
        raise ValueError("Image dimensions must be positive multiples of 16")
    height, width = image_shape
    shape = (height // 16 * (width // 16), PACKED_WIDTH)
    if not isinstance(state, torch.Tensor) or tuple(state.shape) != shape:
        raise ValueError(f"Expected a packed state of shape {shape}")
    if state.device.type != "cpu" or state.dtype != torch.float32 or state.requires_grad:
        raise ValueError("Teacher requests require detached FP32 CPU states")
    if not bool(torch.isfinite(state).all()):
        raise ValueError("The image state contains non-finite values")
    if not isinstance(sigma, (float, int)) or not math.isfinite(sigma) or not 0 < sigma <= 1:
        raise ValueError("sigma must be finite and in (0, 1]")
    return state, float(sigma), (height, width)


def bagel_to_flux(state, rows):
    if tuple(state.shape) != (rows, PACKED_WIDTH):
        raise ValueError("BAGEL state does not match the requested patch count")
    return state.reshape(rows, 2, 2, 16).permute(0, 3, 1, 2).reshape(1, rows, PACKED_WIDTH)


def flux_to_bagel(field, rows):
    if tuple(field.shape) != (1, rows, PACKED_WIDTH):
        raise ValueError("FLUX field does not match the requested patch count")
    return field.reshape(rows, 16, 2, 2).permute(0, 2, 3, 1).reshape(rows, PACKED_WIDTH)


def bagel_to_zimage(state, patch_height, patch_width):
    if tuple(state.shape) != (patch_height * patch_width, PACKED_WIDTH):
        raise ValueError("BAGEL state does not match the requested spatial grid")
    return (state.reshape(patch_height, patch_width, 2, 2, 16).permute(4, 0, 2, 1, 3)
            .reshape(16, 1, patch_height * 2, patch_width * 2))


def zimage_to_bagel(field, patch_height, patch_width):
    if tuple(field.shape) != (16, 1, patch_height * 2, patch_width * 2):
        raise ValueError("Z-Image field does not match the requested spatial grid")
    return (field.reshape(16, patch_height, 2, patch_width, 2).permute(1, 3, 2, 4, 0)
            .reshape(patch_height * patch_width, PACKED_WIDTH))
