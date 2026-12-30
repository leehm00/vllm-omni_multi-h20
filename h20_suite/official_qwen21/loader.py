# SPDX-License-Identifier: Apache-2.0
"""Register SHA-bound official Qwen-Image-2.1 diffusers modules in-process without installing packages."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any

_OFFICIAL_DIR = Path(__file__).resolve().parent
_FALLBACK_REGISTERED = False


def is_official_qwen21_fallback_registered() -> bool:
    """Return True if this process registered the vendored ``official_qwen21`` fallback."""
    return _FALLBACK_REGISTERED


def verify_official_qwen21_manifest(root: Path | None = None) -> tuple[bool, str]:
    """Verify every file listed in ``MANIFEST.json`` matches its exact SHA-256 digest."""
    base = _OFFICIAL_DIR if root is None else Path(root)
    manifest_path = base / "MANIFEST.json"
    if not manifest_path.is_file():
        return (False, f"missing MANIFEST.json at {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return (False, f"failed to parse MANIFEST.json: {exc}")
    if not isinstance(manifest, list) or not manifest:
        return (False, "MANIFEST.json must be a non-empty list")
    for idx, entry in enumerate(manifest):
        if not isinstance(entry, dict) or "path" not in entry or "sha256" not in entry:
            return (False, f"invalid MANIFEST.json entry at index {idx}")
        fname = Path(str(entry["path"])).name
        expected = str(entry["sha256"])
        fpath = base / fname
        if not fpath.is_file():
            return (False, f"missing vendored official file: {fpath}")
        actual = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if actual != expected:
            return (False, f"SHA-256 mismatch for {fpath}: {actual} != {expected}")
    return (True, f"verified {len(manifest)} vendored official_qwen21 files")


def has_transformers_qwen3vl() -> tuple[bool, str]:
    """Check whether the active ``transformers`` exposes Qwen3-VL model and processor classes."""
    try:
        import transformers

        version = str(getattr(transformers, "__version__", "unknown"))
    except Exception as exc:
        return (False, f"transformers import failed: {exc}")
    missing = [
        name
        for name in ("Qwen3VLForConditionalGeneration", "Qwen3VLProcessor")
        if not hasattr(transformers, name)
    ]
    if missing:
        return (False, f"transformers=={version} lacks {missing}")
    return (True, f"transformers=={version} exposes Qwen3VLForConditionalGeneration and Qwen3VLProcessor")


def load_official_qwen21(*, skip_checks: bool = False) -> tuple[Any, Any]:
    """Verify SHA-256 digests and register official Qwen-Image-2.1 classes into ``diffusers`` in-process.

    Idempotent if called multiple times in the same process. Rolls back ``sys.modules`` and
    ``diffusers`` attributes if any module fails to load. Never edits installed packages on disk.
    """
    global _FALLBACK_REGISTERED
    if not skip_checks:
        tf_ok, tf_msg = has_transformers_qwen3vl()
        if not tf_ok:
            raise RuntimeError(f"Cannot register vendored official_qwen21: {tf_msg}")
        man_ok, man_msg = verify_official_qwen21_manifest(_OFFICIAL_DIR)
        if not man_ok:
            raise ValueError(f"Cannot register vendored official_qwen21: {man_msg}")

    import diffusers
    import diffusers.models

    _MISSING = object()
    newly_added_modules: list[str] = []
    saved_attrs: list[tuple[Any, str, Any]] = []

    def _set_attr_tracked(obj: Any, name: str, val: Any) -> None:
        prev = getattr(obj, name, _MISSING)
        saved_attrs.append((obj, name, prev))
        setattr(obj, name, val)

    def _load_module(mod_name: str, filename: str) -> Any:
        existing = sys.modules.get(mod_name)
        if existing is not None:
            return existing
        fpath = _OFFICIAL_DIR / filename
        spec = importlib.util.spec_from_file_location(mod_name, fpath)
        if spec is None or spec.loader is None:
            raise ImportError(f"Failed to create module spec for {fpath}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        newly_added_modules.append(mod_name)
        try:
            spec.loader.exec_module(mod)
        except BaseException:
            sys.modules.pop(mod_name, None)
            if mod_name in newly_added_modules:
                newly_added_modules.remove(mod_name)
            raise
        return mod

    package = "diffusers.pipelines.qwenimage21"
    model_module = None
    try:
        # pipeline_qwenimage21.py imports these classes from diffusers.models at module load time,
        # so attach them immediately and roll back on failure via saved_attrs.
        for parent, filename, cls_name in (
            ("diffusers.models.autoencoders", "autoencoder_kl_qwenimage21.py", "AutoencoderKLQwenImage21"),
            ("diffusers.models.transformers", "transformer_qwenimage21.py", "QwenImage21Transformer2DModel"),
        ):
            loaded = _load_module(f"{parent}.{filename[:-3]}", filename)
            cls_obj = getattr(loaded, cls_name)
            _set_attr_tracked(diffusers.models, cls_name, cls_obj)
            _set_attr_tracked(diffusers, cls_name, cls_obj)
            if filename.startswith("transformer_"):
                model_module = loaded

        if package not in sys.modules:
            new_package = types.ModuleType(package)
            new_package.__path__ = [str(_OFFICIAL_DIR)]
            sys.modules[package] = new_package
            newly_added_modules.append(package)
        pipeline_mod = _load_module(f"{package}.pipeline_qwenimage21", "pipeline_qwenimage21.py")
        pipe_cls = pipeline_mod.QwenImage21Pipeline
        _set_attr_tracked(diffusers, "QwenImage21Pipeline", pipe_cls)
    except BaseException:
        for obj, name, prev in reversed(saved_attrs):
            if prev is _MISSING:
                if hasattr(obj, name):
                    delattr(obj, name)
            else:
                setattr(obj, name, prev)
        for mod_name in reversed(newly_added_modules):
            sys.modules.pop(mod_name, None)
        raise

    _FALLBACK_REGISTERED = True
    return pipe_cls, model_module
