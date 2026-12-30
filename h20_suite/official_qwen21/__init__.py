# SPDX-License-Identifier: Apache-2.0
"""Vendored SHA-256 verified official diffusers modules for Qwen-Image-2.1 offline fallback."""

from .loader import (
    has_transformers_qwen3vl,
    is_official_qwen21_fallback_registered,
    load_official_qwen21,
    verify_official_qwen21_manifest,
)

__all__ = [
    "has_transformers_qwen3vl",
    "is_official_qwen21_fallback_registered",
    "load_official_qwen21",
    "verify_official_qwen21_manifest",
]
