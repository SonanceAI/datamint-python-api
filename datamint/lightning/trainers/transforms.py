"""Shared Albumentations channel-handling helpers for trainers."""
from __future__ import annotations

from typing import Any

import albumentations as A
import numpy as np
from albucore import is_rgb_image


class EnsureRGB(A.ToRGB):
    """Convert grayscale images to RGB without warning when already RGB."""

    def apply(self, img: np.ndarray, **params: Any) -> np.ndarray:
        if is_rgb_image(img):
            return np.ascontiguousarray(img)
        return super().apply(img, **params)


def validate_in_channels(in_channels: int) -> int:
    """Validate that ``in_channels`` is a positive integer channel count."""
    if isinstance(in_channels, bool) or not isinstance(in_channels, int) or in_channels < 1:
        raise ValueError(f"in_channels must be a positive integer, got {in_channels!r}")
    return in_channels


def build_channel_transform(in_channels: int) -> A.BasicTransform:
    """Return an Albumentations transform producing ``in_channels`` channels.

    Grayscale models receive a single channel, RGB models explicitly convert
    grayscale inputs to RGB, and other channel counts are left untouched (the
    caller is expected to supply matching multi-channel inputs).
    """
    validate_in_channels(in_channels)
    if in_channels == 1:
        return A.ToGray(num_output_channels=1, p=1.0)
    if in_channels == 3:
        return EnsureRGB(p=1.0)
    return A.NoOp()


def build_normalize_transform(in_channels: int) -> A.BasicTransform:
    """Return a normalization transform matching ``in_channels``."""
    validate_in_channels(in_channels)
    if in_channels == 1:
        return A.Normalize(mean=(0.5,), std=(0.5,))
    if in_channels == 3:
        return A.Normalize()
    stats = (0.5,) * in_channels
    return A.Normalize(mean=stats, std=stats)
