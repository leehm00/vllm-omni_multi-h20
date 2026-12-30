# SPDX-License-Identifier: Apache-2.0
"""Offline H20 path discovery, input SHA-256 preflight, GPU UUID lease, and zero-offload verification."""

from __future__ import annotations

import fcntl
import glob
import hashlib
import json
import os
import struct
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence


REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_ROOT = REPO_ROOT / "assets"
DEFAULT_QWEN_LIGHTNING_LORA_NAME = "Qwen-Image-Edit-2509-Lightning-8steps-V1.0-bf16.safetensors"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _first_existing_dir(candidates: list[str | Path | None], *, marker_files: tuple[str, ...] = ()) -> Path | None:
    for item in candidates:
        if not item:
            continue
        p = Path(str(item)).expanduser()
        if not p.is_dir():
            continue
        if marker_files and not any((p / m).exists() for m in marker_files):
            continue
        return p.resolve()
    return None


def _first_existing_file(candidates: list[str | Path | None]) -> Path | None:
    for item in candidates:
        if not item:
            continue
        p = Path(str(item)).expanduser()
        if p.is_file():
            return p.resolve()
    return None


def find_qwen_model(override: str | Path | None = None) -> Path | None:
    """Locate multi-reference Qwen-Image-Edit-2509 / 2511 without silently falling back to single-ref."""
    candidates: list[str | Path | None] = [
        override,
        os.environ.get("MULTIH20_QWEN_MODEL"),
        "/data7/homie/models/Qwen-Image-Edit-2509",
        "/data7/homie/models/Qwen/Qwen-Image-Edit-2509",
        "/data7/homie/models/Qwen-Image-Edit-2511",
        "/data7/homie/models/Qwen/Qwen-Image-Edit-2511",
        "/data7/homie/models/Qwen--Qwen-Image-Edit-2509",
        "/data7/homie/models/Qwen--Qwen-Image-Edit-2511",
        "/mnt/sdb/homie/models/Qwen/Qwen-Image-Edit-2509",
        "/mnt/sda1/models/Qwen-Image-Edit-2509",
        "/mnt/sda1/models/Qwen/Qwen-Image-Edit-2509",
    ]
    for pattern in (
        "/data7/homie/models/*Qwen-Image-Edit-25*",
        "/data7/homie/models/*/*Qwen-Image-Edit-25*",
        "/data7/homie/.cache/huggingface/hub/models--*Qwen-Image-Edit-25*/snapshots/*",
        "/data7/homie/.cache/modelscope/hub/*/*Qwen-Image-Edit-25*",
        "/home/hongmin/.cache/huggingface/hub/models--*Qwen-Image-Edit-25*/snapshots/*",
    ):
        candidates.extend(sorted(glob.glob(pattern)))
    return _first_existing_dir(candidates, marker_files=("model_index.json", "config.json"))


def validate_safetensors_header(path: Path) -> tuple[bool, str]:
    """Validate minimal safetensors binary header so LFS pointers, HTML errors, and truncated files fail fast."""
    if not path.is_file():
        return (False, f"missing file: {path}")
    file_size = path.stat().st_size
    if file_size < 16:
        return (False, f"file too small ({file_size} bytes)")
    with path.open("rb") as fh:
        raw = fh.read(8)
        if len(raw) < 8:
            return (False, f"short safetensors header prefix ({len(raw)} bytes)")
        header_len = struct.unpack("<Q", raw)[0]
        if header_len == 0 or header_len >= 100 * 1024 * 1024 or (8 + header_len) > file_size:
            return (
                False,
                f"invalid safetensors header_len={header_len} for file_size={file_size} "
                "(likely Git LFS pointer, HTML error, or truncated download)",
            )
        read_len = header_len if header_len <= 16 * 1024 * 1024 else 4096
        raw_hdr = fh.read(read_len)
    if not raw_hdr.startswith(b"{"):
        return (False, "invalid safetensors header (does not start with '{')")
    if header_len <= 16 * 1024 * 1024:
        try:
            hdr_obj = json.loads(raw_hdr.decode("utf-8"))
        except Exception as exc:
            return (False, f"invalid safetensors JSON header: {exc}")
        if not isinstance(hdr_obj, dict):
            return (False, "invalid safetensors JSON header (expected object)")
    return (True, "ok")


def find_qwen_lightning_lora(
    override: str | Path | None = None,
    qwen_model_path: str | Path | None = None,
    *,
    validate: bool = False,
) -> Path | None:
    """Locate offline Qwen-Image-Edit-2509-Lightning 8-step LoRA safetensors."""
    eff_qwen_dir = Path(qwen_model_path).expanduser() if qwen_model_path else find_qwen_model()
    candidates: list[str | Path | None] = [
        override,
        os.environ.get("QWEN_LIGHTNING_LORA"),
        f"/data7/homie/models/Qwen-Image-Edit-2509/{DEFAULT_QWEN_LIGHTNING_LORA_NAME}",
        (eff_qwen_dir / DEFAULT_QWEN_LIGHTNING_LORA_NAME) if eff_qwen_dir is not None else None,
        f"/mnt/sda1/models/Qwen-Image-Edit-2509/{DEFAULT_QWEN_LIGHTNING_LORA_NAME}",
    ]
    found = _first_existing_file(candidates)
    if found is not None and validate:
        ok, reason = validate_safetensors_header(found)
        if not ok:
            raise ValueError(f"Corrupted Qwen Lightning LoRA safetensors at {found}: {reason}")
    return found


def find_flux2_model(override: str | Path | None = None) -> Path | None:
    """Locate FLUX.2-klein-4B if present on the machine."""
    candidates: list[str | Path | None] = [
        override,
        os.environ.get("MULTIH20_FLUX2_MODEL"),
        "/data7/homie/models/FLUX.2-klein-4B",
        "/data7/homie/models/black-forest-labs/FLUX.2-klein-4B",
        "/data7/homie/models/black-forest-labs--FLUX.2-klein-4B",
        "/mnt/sdb/homie/models/FLUX.2-klein-4B",
        "/mnt/sda1/models/FLUX.2-klein-4B",
    ]
    for pattern in (
        "/data7/homie/models/*FLUX.2*klein*",
        "/data7/homie/models/*/*FLUX.2*klein*",
        "/data7/homie/models/*flux2*klein*",
        "/data7/homie/models/*/*flux2*klein*",
        "/data7/homie/.cache/huggingface/hub/models--*FLUX.2*klein*/snapshots/*",
        "/data7/homie/.cache/modelscope/hub/*/*FLUX.2*klein*",
        "/home/hongmin/.cache/huggingface/hub/models--*FLUX.2*klein*/snapshots/*",
    ):
        candidates.extend(sorted(glob.glob(pattern)))
    return _first_existing_dir(candidates, marker_files=("model_index.json", "config.json"))


def find_omnigen2_model(override: str | Path | None = None) -> Path | None:
    """Locate OmniGen2/OmniGen2 standalone weights directory if present on the machine."""
    candidates: list[str | Path | None] = [
        override,
        os.environ.get("MULTIH20_OMNIGEN2_MODEL"),
        "/data7/homie/models/OmniGen2",
        "/data7/homie/models/OmniGen2/OmniGen2",
        "/data7/homie/models/OmniGen2--OmniGen2",
        "/data7/homie/models/VectorSpaceLab/OmniGen2",
        "/data7/homie/models/VectorSpaceLab--OmniGen2",
        "/mnt/sdb/homie/models/OmniGen2",
        "/mnt/sda1/models/OmniGen2",
    ]
    for pattern in (
        "/data7/homie/models/*OmniGen2*",
        "/data7/homie/models/*/*OmniGen2*",
        "/data7/homie/models/*omnigen2*",
        "/data7/homie/models/*/*omnigen2*",
        "/data7/homie/.cache/huggingface/hub/models--*OmniGen2*/snapshots/*",
        "/data7/homie/.cache/modelscope/hub/*/*OmniGen2*",
        "/home/hongmin/.cache/huggingface/hub/models--*OmniGen2*/snapshots/*",
    ):
        candidates.extend(sorted(glob.glob(pattern)))
    return _first_existing_dir(candidates, marker_files=("model_index.json", "transformer/config.json"))


def find_clip_model(override: str | Path | None = None) -> Path | None:
    """Locate offline openai/clip-vit-base-patch32 directory."""
    candidates: list[str | Path | None] = [
        override,
        os.environ.get("MULTIH20_CLIP_MODEL"),
        "/data7/homie/models/clip-vit-base-patch32",
        "/data7/homie/models/openai/clip-vit-base-patch32",
        "/data7/homie/models/openai--clip-vit-base-patch32",
        "/mnt/sdb/homie/models/clip-vit-base-patch32",
        "/mnt/sda1/lys/metric_cache/clip-vit-base-patch32",
        "/mnt/sda1/models/clip-vit-base-patch32",
    ]
    for pattern in (
        "/data7/homie/models/*clip*",
        "/data7/homie/models/*/*clip*",
        "/data7/homie/.cache/modelscope/hub/*/*clip*",
        "/data7/homie/.cache/huggingface/hub/models--openai--clip-vit-base-patch32/snapshots/*",
        "/home/hongmin/.cache/huggingface/hub/models--openai--clip-vit-base-patch32/snapshots/*",
        str(Path.home() / ".cache/huggingface/hub/models--openai--clip-vit-base-patch32/snapshots/*"),
    ):
        candidates.extend(sorted(glob.glob(pattern)))
    return _first_existing_dir(candidates, marker_files=("config.json",))


def find_lpips_alexnet_weights() -> Path | None:
    """Locate offline AlexNet weights used by LPIPS so torchvision never attempts network access."""
    candidates: list[str | Path | None] = [
        os.environ.get("MULTIH20_ALEXNET_PTH"),
        "/data7/homie/.cache/torch/hub/checkpoints/alexnet-owt-7be5be79.pth",
        "/data7/homie/models/alexnet-owt-7be5be79.pth",
        "/home/hongmin/.cache/torch/hub/checkpoints/alexnet-owt-7be5be79.pth",
        Path.home() / ".cache/torch/hub/checkpoints/alexnet-owt-7be5be79.pth",
    ]
    return _first_existing_file(candidates)


def find_vlm_judge_model(override: str | Path | None = None) -> Path | None:
    """Optional offline Qwen2.5-VL judge model on H20 (/data7/homie/models/Qwen2.5-VL-*)."""
    candidates: list[str | Path | None] = [
        override,
        os.environ.get("MULTIH20_VLM_JUDGE"),
        "/data7/homie/models/Qwen2.5-VL-7B-Instruct",
        "/data7/homie/models/Qwen/Qwen2.5-VL-7B-Instruct",
        "/data7/homie/models/Qwen2.5-VL-72B-Instruct-AWQ",
    ]
    return _first_existing_dir(candidates, marker_files=("config.json",))


def _first_existing_dataset_dir(candidates: list[str | Path | None]) -> Path | None:
    exts = {".parquet", ".arrow", ".json", ".jsonl", ".tar", ".tgz", ".gz"}
    for item in candidates:
        if not item:
            continue
        p = Path(str(item)).expanduser()
        if not p.is_dir():
            continue
        has_data = False
        for sub in (p, p / "data", p / "Benchmark", p / "Multiturn", p / "Parquet", p / "dev", p / "test"):
            if sub.is_dir():
                for child in sub.iterdir():
                    if child.is_file() and child.suffix.lower() in exts:
                        has_data = True
                        break
                    if child.is_dir() and any(
                        grand.is_file() and grand.suffix.lower() in exts for grand in child.iterdir()
                    ):
                        has_data = True
                        break
            if has_data:
                break
        if has_data:
            return p.resolve()
    return None


def find_magicbrush_dataset(override: str | Path | None = None) -> Path | None:
    """Locate offline osunlp/MagicBrush dataset directory if downloaded."""
    candidates: list[str | Path | None] = [
        override,
        os.environ.get("MULTIH20_MAGICBRUSH_DIR"),
        "/data7/homie/datasets/MagicBrush",
        "/data7/homie/datasets/magicbrush",
        "/data7/homie/datasets/osunlp--MagicBrush",
        "/mnt/sda1/datasets/MagicBrush",
        "/home/hongmin/datasets/MagicBrush",
    ]
    for pattern in (
        "/data7/homie/datasets/*MagicBrush*",
        "/data7/homie/datasets/*magicbrush*",
        "/data7/homie/.cache/huggingface/hub/datasets--*MagicBrush*/snapshots/*",
        "/home/hongmin/.cache/huggingface/hub/datasets--*MagicBrush*/snapshots/*",
    ):
        candidates.extend(sorted(glob.glob(pattern)))
    return _first_existing_dataset_dir(candidates)


def find_imgedit_dataset(override: str | Path | None = None) -> Path | None:
    """Locate offline sysuyy/ImgEdit (Benchmark) dataset directory if downloaded."""
    candidates: list[str | Path | None] = [
        override,
        os.environ.get("MULTIH20_IMGEDIT_DIR"),
        "/data7/homie/datasets/ImgEdit",
        "/data7/homie/datasets/ImgEdit-Bench",
        "/data7/homie/datasets/imgedit",
        "/data7/homie/datasets/sysuyy--ImgEdit",
        "/mnt/sda1/datasets/ImgEdit",
        "/home/hongmin/datasets/ImgEdit",
    ]
    for pattern in (
        "/data7/homie/datasets/*ImgEdit*",
        "/data7/homie/datasets/*imgedit*",
        "/data7/homie/.cache/huggingface/hub/datasets--*ImgEdit*/snapshots/*",
        "/home/hongmin/.cache/huggingface/hub/datasets--*ImgEdit*/snapshots/*",
    ):
        candidates.extend(sorted(glob.glob(pattern)))
    return _first_existing_dataset_dir(candidates)


def find_qwen21_model(override: str | Path | None = None) -> Path | None:
    """Locate standalone Qwen-Image-2.1 weights offline (requires model_index.json + transformer/config.json)."""
    candidates: list[str | Path | None] = [
        override,
        os.environ.get("MULTIH20_QWEN21_MODEL"),
        "/data7/homie/models/Qwen-Image-2.1",
        "/data7/homie/models/Qwen/Qwen-Image-2.1",
        "/mnt/sda1/models/Qwen-Image-2.1",
        "/mnt/sdb/models/Qwen-Image-2.1",
        "/mnt/sdb/homie/models/Qwen/Qwen-Image-2.1",
    ]
    for pattern in (
        "/data7/homie/models/*Qwen-Image-2.1*",
        "/data7/homie/models/*/*Qwen-Image-2.1*",
        "/data7/homie/.cache/huggingface/hub/models--*Qwen-Image-2.1*/snapshots/*",
        "/home/hongmin/.cache/huggingface/hub/models--*Qwen-Image-2.1*/snapshots/*",
    ):
        candidates.extend(sorted(glob.glob(pattern)))
    for item in candidates:
        if not item:
            continue
        p = Path(str(item)).expanduser()
        if p.is_dir() and (p / "model_index.json").is_file() and (p / "transformer" / "config.json").is_file():
            return p.resolve()
    return None


def find_omnicontext_dataset(override: str | Path | None = None) -> Path | None:
    """Locate offline OmniContext Arrow dataset directory for native-resolution hydration."""
    candidates: list[str | Path | None] = [
        override,
        os.environ.get("MULTIH20_OMNICONTEXT_DIR"),
        "/data7/homie/datasets/OmniContext",
        "/data7/homie/datasets/omnicontext",
        "/mnt/sda1/datasets/OmniContext",
        "/home/hongmin/datasets/OmniContext",
    ]
    for pattern in (
        "/data7/homie/datasets/*OmniContext*",
        "/data7/homie/datasets/*omnicontext*",
    ):
        candidates.extend(sorted(glob.glob(pattern)))
    for item in candidates:
        if not item:
            continue
        p = Path(str(item)).expanduser()
        if not p.is_dir():
            continue
        if (p / "data-00000-of-00002.arrow").is_file() or any(p.glob("*.arrow")):
            return p.resolve()
    return None


def _native_diffusers_qwen21() -> tuple[bool, str, str]:
    """Read-only check for native ``diffusers.QwenImage21Pipeline`` (returns ``(ok, diffusers_ver, detail)``)."""
    try:
        import diffusers

        version = str(getattr(diffusers, "__version__", "unknown"))
    except Exception as exc:
        return (False, "unknown", f"diffusers import failed: {exc}")
    try:
        from .official_qwen21 import is_official_qwen21_fallback_registered

        if is_official_qwen21_fallback_registered():
            return (
                False,
                version,
                f"vendored official_qwen21 fallback already registered (diffusers=={version})",
            )
    except Exception:
        pass
    if hasattr(diffusers, "QwenImage21Pipeline"):
        return (True, version, f"diffusers=={version} exposes QwenImage21Pipeline")
    try:
        from diffusers import QwenImage21Pipeline  # noqa: F401

        return (True, version, f"diffusers=={version} exposes QwenImage21Pipeline")
    except Exception as exc:
        return (False, version, f"diffusers=={version} lacks QwenImage21Pipeline ({exc})")


def has_diffusers_qwen21() -> tuple[bool, str]:
    """Read-only check whether native ``diffusers`` OR vendored ``official_qwen21`` fallback is ready."""
    native_ok, diff_ver, native_msg = _native_diffusers_qwen21()
    if native_ok:
        return (True, native_msg)
    if diff_ver == "unknown":
        return (False, native_msg)
    try:
        from .official_qwen21 import has_transformers_qwen3vl, verify_official_qwen21_manifest
    except Exception as exc:
        return (False, f"{native_msg}; official_qwen21 import failed: {exc}")
    tf_ok, tf_msg = has_transformers_qwen3vl()
    if not tf_ok:
        return (False, f"{native_msg}; fallback unavailable: {tf_msg}")
    try:
        man_ok, man_msg = verify_official_qwen21_manifest()
    except Exception as exc:
        return (False, f"{native_msg}; fallback manifest check failed: {exc}")
    if not man_ok:
        return (False, f"{native_msg}; fallback unavailable: {man_msg}")
    return (
        True,
        f"vendored official_qwen21 fallback available (diffusers=={diff_ver}, {tf_msg}, {man_msg})",
    )


def ensure_diffusers_qwen21() -> tuple[bool, str]:
    """Ensure ``diffusers.QwenImage21Pipeline`` is importable, registering vendored fallback if needed."""
    native_ok, diff_ver, native_msg = _native_diffusers_qwen21()
    if native_ok:
        return (True, native_msg)
    if diff_ver == "unknown":
        return (False, native_msg)
    try:
        from .official_qwen21 import has_transformers_qwen3vl, load_official_qwen21, verify_official_qwen21_manifest
    except Exception as exc:
        return (False, f"{native_msg}; official_qwen21 import failed: {exc}")
    tf_ok, tf_msg = has_transformers_qwen3vl()
    if not tf_ok:
        return (False, f"{native_msg}; fallback unavailable: {tf_msg}")
    try:
        man_ok, man_msg = verify_official_qwen21_manifest()
    except Exception as exc:
        return (False, f"{native_msg}; fallback manifest check failed: {exc}")
    if not man_ok:
        return (False, f"{native_msg}; fallback unavailable: {man_msg}")
    try:
        load_official_qwen21(skip_checks=True)
    except Exception as exc:
        return (False, f"{native_msg}; failed to register official_qwen21 fallback: {exc}")
    try:
        import transformers

        tf_ver = str(getattr(transformers, "__version__", "unknown"))
    except Exception:
        tf_ver = "unknown"
    return (
        True,
        f"registered vendored official_qwen21 fallback (diffusers=={diff_ver}, transformers=={tf_ver})",
    )


def default_results_root(override: str | Path | None = None) -> Path:
    """Choose default output directory (/data7/homie/data/vllm-omni-multi-h20 on H20, else ./results)."""
    if override:
        return Path(override).expanduser().resolve()
    env_root = os.environ.get("MULTIH20_RESULTS_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    h20_base = Path("/data7/homie/data")
    if h20_base.is_dir() and os.access(h20_base, os.W_OK):
        return (h20_base / "vllm-omni-multi-h20").resolve()
    return (REPO_ROOT / "results").resolve()


def discover_environment(
    *,
    qwen_override: str | Path | None = None,
    qwen_lightning_lora_override: str | Path | None = None,
    qwen21_override: str | Path | None = None,
    flux2_override: str | Path | None = None,
    omnigen2_override: str | Path | None = None,
    clip_override: str | Path | None = None,
    vlm_judge_override: str | Path | None = None,
    magicbrush_override: str | Path | None = None,
    imgedit_override: str | Path | None = None,
    omnicontext_override: str | Path | None = None,
    out_override: str | Path | None = None,
) -> dict[str, Any]:
    qwen = find_qwen_model(qwen_override)
    ql = find_qwen_lightning_lora(qwen_lightning_lora_override, qwen_model_path=qwen)
    qwen21 = find_qwen21_model(qwen21_override)
    qwen21_ok, qwen21_msg = has_diffusers_qwen21()
    flux2 = find_flux2_model(flux2_override)
    omnigen2 = find_omnigen2_model(omnigen2_override)
    clip = find_clip_model(clip_override)
    alexnet = find_lpips_alexnet_weights()
    vlm_judge = find_vlm_judge_model(vlm_judge_override)
    magicbrush = find_magicbrush_dataset(magicbrush_override)
    imgedit = find_imgedit_dataset(imgedit_override)
    omnicontext = find_omnicontext_dataset(omnicontext_override)
    out_root = default_results_root(out_override)
    ql_check: dict[str, Any] | None = None
    if ql is not None:
        ql_ok, ql_msg = validate_safetensors_header(ql)
        ql_check = {"path": str(ql), "valid": bool(ql_ok), "reason": str(ql_msg)}
    return {
        "repo_root": str(REPO_ROOT),
        "assets_root": str(ASSETS_ROOT),
        "results_root": str(out_root),
        "qwen_model": str(qwen) if qwen is not None else None,
        "qwen_lightning_lora": str(ql) if ql else None,
        "qwen21_model": str(qwen21) if qwen21 is not None else None,
        "diffusers_qwen21_available": bool(qwen21_ok),
        "diffusers_qwen21_detail": str(qwen21_msg),
        "check_safetensors": {"qwen_lightning_lora": ql_check},
        "flux2_model": str(flux2) if flux2 is not None else None,
        "omnigen2_model": str(omnigen2) if omnigen2 is not None else None,
        "clip_model": str(clip) if clip is not None else None,
        "lpips_alexnet_weights": str(alexnet) if alexnet is not None else None,
        "vlm_judge_model": str(vlm_judge) if vlm_judge is not None else None,
        "magicbrush_dataset": str(magicbrush) if magicbrush is not None else None,
        "imgedit_dataset": str(imgedit) if imgedit is not None else None,
        "omnicontext_dataset": str(omnicontext) if omnicontext is not None else None,
    }


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_assets(assets_root: Path = ASSETS_ROOT) -> dict[str, Any]:
    """Verify every PNG registered in multiref_dev6, waterfall_k1_4, and multiref_holdout12 matches SHA-256."""
    checked = 0
    details: dict[str, Any] = {}

    for bundle_name in ("multiref_dev6", "multiref_holdout12"):
        root = assets_root / bundle_name
        reg = json.loads((root / "REGISTRATION.json").read_text(encoding="utf-8"))
        n_files = 0
        for case in reg["cases"]:
            for rec in case["images"]:
                img_path = root / rec["path"]
                if not img_path.is_file():
                    raise FileNotFoundError(f"Missing {bundle_name} asset: {img_path}")
                digest = _file_sha256(img_path)
                if digest != rec["sha256"]:
                    raise ValueError(f"SHA256 mismatch for {img_path}: {digest} != {rec['sha256']}")
                checked += 1
                n_files += 1
        details[bundle_name] = {"cases": len(reg["cases"]), "files_verified": n_files}

    wf_root = assets_root / "waterfall_k1_4"
    wf_reg = json.loads((wf_root / "REGISTRATION.json").read_text(encoding="utf-8"))
    wf_files = 0

    def _verify_variants(node: dict[str, Any]) -> None:
        nonlocal checked, wf_files
        for res_key in ("512", "1024"):
            var = node["variants"][res_key]
            img_path = wf_root / var["path"]
            if not img_path.is_file():
                raise FileNotFoundError(f"Missing waterfall asset: {img_path}")
            digest = _file_sha256(img_path)
            if digest != var["sha256"]:
                raise ValueError(f"SHA256 mismatch for {img_path}: {digest} != {var['sha256']}")
            checked += 1
            wf_files += 1

    for case in wf_reg["cases"]:
        for rec in case["images"]:
            _verify_variants(rec)
    for sp in wf_reg.get("swap_pairs", []):
        for key in ("A", "B", "C", "A_prime", "B_prime", "C_prime"):
            if key in sp:
                _verify_variants(sp[key])
    details["waterfall_k1_4"] = {
        "cases": len(wf_reg["cases"]),
        "swap_pairs": len(wf_reg.get("swap_pairs", [])),
        "files_verified": wf_files,
    }
    return {"verified_files": checked, "bundles": details}


def verify_v2_assets(
    assets_root: Path = ASSETS_ROOT,
    *,
    qwen_lightning_lora_override: str | Path | None = None,
    qwen_model_override: str | Path | None = None,
    validate_qwen_lightning: bool = True,
) -> dict[str, Any]:
    """Verify all 5 v1+v2 asset bundles (dev6, waterfall, holdout12, cal12, final36) & zero overlap."""
    base = verify_assets(assets_root)
    checked = int(base["verified_files"])
    details = dict(base["bundles"])

    for bundle_name in ("multiref_cal12", "multiref_final36"):
        root = assets_root / bundle_name
        reg = json.loads((root / "REGISTRATION.json").read_text(encoding="utf-8"))
        n_files = 0
        for case in reg["cases"]:
            for rec in case["images"]:
                img_path = root / rec["path"]
                if not img_path.is_file():
                    raise FileNotFoundError(f"Missing {bundle_name} asset: {img_path}")
                digest = _file_sha256(img_path)
                if digest != rec["sha256"]:
                    raise ValueError(f"SHA256 mismatch for {img_path}: {digest} != {rec['sha256']}")
                checked += 1
                n_files += 1
        details[bundle_name] = {"cases": len(reg["cases"]), "files_verified": n_files}

    # Verify strict zero overlap across dev6, waterfall_k1_4, holdout12(Val12), cal12, final36
    seen_keys: dict[str, str] = {}
    seen_orig_shas: dict[str, str] = {}
    for bname in ("multiref_dev6", "multiref_holdout12", "multiref_cal12", "multiref_final36"):
        reg = json.loads((assets_root / bname / "REGISTRATION.json").read_text(encoding="utf-8"))
        for case in reg["cases"]:
            k = str(case["key"])
            if k in seen_keys:
                raise ValueError(f"Duplicate key {k} across {seen_keys[k]} and {bname}")
            seen_keys[k] = bname
            for rec in case["images"]:
                osh = str(rec.get("original_rgb_sha256") or rec["rgb_sha256"])
                if osh in seen_orig_shas and seen_orig_shas[osh] != bname:
                    raise ValueError(f"Duplicate original_rgb_sha256 {osh} across {seen_orig_shas[osh]} and {bname}")
                seen_orig_shas[osh] = bname

    wf_reg = json.loads((assets_root / "waterfall_k1_4" / "REGISTRATION.json").read_text(encoding="utf-8"))
    for case in wf_reg["cases"]:
        for sk in case.get("metadata", {}).get("source_keys", []):
            if str(sk) in seen_keys:
                raise ValueError(f"Waterfall source key {sk} overlaps {seen_keys[str(sk)]}")
    for sp in wf_reg.get("swap_pairs", []):
        for key in ("A", "B", "C", "A_prime", "B_prime", "C_prime"):
            if key in sp and isinstance(sp[key], dict):
                osh = str(sp[key].get("original_rgb_sha256") or "")
                if osh and osh in seen_orig_shas:
                    raise ValueError(f"Waterfall swap hash {osh} overlaps {seen_orig_shas[osh]}")

    check_safetensors: dict[str, Any] = {"qwen_lightning_lora": None}
    if validate_qwen_lightning:
        eff_qwen = find_qwen_model(qwen_model_override)
        lora_path = find_qwen_lightning_lora(qwen_lightning_lora_override, qwen_model_path=eff_qwen)
        if lora_path is not None:
            ok, reason = validate_safetensors_header(lora_path)
            if not ok:
                raise ValueError(f"Corrupted Qwen Lightning LoRA safetensors at {lora_path}: {reason}")
            check_safetensors["qwen_lightning_lora"] = {"path": str(lora_path), "valid": True, "reason": reason}

    return {
        "verified_files": checked,
        "bundles": details,
        "disjoint_keys": len(seen_keys),
        "disjoint_hashes": len(seen_orig_shas),
        "check_safetensors": check_safetensors,
    }


def verify_native_assets(
    assets_root: Path = ASSETS_ROOT,
    splits: Sequence[str] = ("multiref_cal12_native", "multiref_holdout12_native", "multiref_final36_native"),
) -> dict[str, Any]:
    """Verify SHA-256 of any materialized ``*_native`` bundles without failing if absent."""
    details: dict[str, Any] = {}
    all_available = True
    total_verified = 0
    for bname in splits:
        root = assets_root / bname
        reg_path = root / "REGISTRATION.json"
        if not reg_path.is_file():
            all_available = False
            details[bname] = {"available": False, "cases": 0, "files_verified": 0}
            continue
        reg = json.loads(reg_path.read_text(encoding="utf-8"))
        n_files = 0
        for case in reg["cases"]:
            for rec in case["images"]:
                img_path = root / rec["path"]
                if not img_path.is_file():
                    raise FileNotFoundError(f"Missing native asset: {img_path}")
                digest = _file_sha256(img_path)
                if digest != rec["sha256"]:
                    raise ValueError(f"SHA256 mismatch for {img_path}: {digest} != {rec['sha256']}")
                n_files += 1
        total_verified += n_files
        details[bname] = {
            "available": True,
            "cases": len(reg["cases"]),
            "files_verified": n_files,
            "resolution_mode": reg.get("resolution_mode"),
        }
    return {
        "all_available": bool(all_available),
        "verified_files": total_verified,
        "bundles": details,
    }


def nvidia_smi_query(gpu_idx: int) -> dict[str, Any]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(gpu_idx),
            "--query-gpu=name,uuid,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    name, uuid_str, used_str, total_str = [x.strip() for x in out.split(",")]
    return {
        "gpu_index": int(gpu_idx),
        "name": name,
        "uuid": uuid_str,
        "memory_used_mib": int(used_str),
        "memory_total_mib": int(total_str),
    }


def list_gpus() -> list[dict[str, Any]]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,name,uuid,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    gpus: list[dict[str, Any]] = []
    for line in out.splitlines():
        if not line.strip():
            continue
        idx_s, name, uuid_s, used_s, tot_s = [x.strip() for x in line.split(",")]
        gpus.append(
            {
                "index": int(idx_s),
                "name": name,
                "uuid": uuid_s,
                "memory_used_mib": int(used_s),
                "memory_total_mib": int(tot_s),
            }
        )
    return gpus


def gpu_lock_path(gpu_idx: int) -> Path:
    tmp_dir = Path(os.environ.get("TMPDIR", "/tmp"))
    tmp_dir.mkdir(parents=True, exist_ok=True)
    return tmp_dir / f"multiref-h20-{os.getuid()}-gpu{int(gpu_idx)}.lock"


def is_gpu_lock_free(gpu_idx: int) -> bool:
    lock_path = str(gpu_lock_path(gpu_idx))
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    else:
        fcntl.flock(fd, fcntl.LOCK_UN)
        return True
    finally:
        os.close(fd)


def wait_gpu_idle(
    gpu_idx: int,
    *,
    max_used_mib: int = 1024,
    timeout_s: float = 15.0,
    poll_interval_s: float = 1.0,
) -> dict[str, Any]:
    """Wait briefly for post-exit CUDA driver VRAM reclamation before starting the next shard."""
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    interval = max(0.05, float(poll_interval_s))
    info = nvidia_smi_query(gpu_idx)
    while int(info["memory_used_mib"]) >= int(max_used_mib):
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            break
        time.sleep(min(interval, rem))
        info = nvidia_smi_query(gpu_idx)
    return info


def select_idle_gpus(
    requested: str | None = None,
    *,
    max_used_mib: int = 1024,
    gpus_inventory: list[dict[str, Any]] | None = None,
    env: dict[str, str] | None = None,
    check_lock: bool | None = None,
) -> list[int]:
    """Select idle physical GPU indices, honoring explicit indices/UUIDs or CUDA_VISIBLE_DEVICES."""
    inv = gpus_inventory if gpus_inventory is not None else list_gpus()
    by_idx = {int(g["index"]): g for g in inv}
    by_uuid = {str(g["uuid"]): int(g["index"]) for g in inv}
    environ = env if env is not None else dict(os.environ)

    def _resolve_tokens(raw: str) -> list[int]:
        out: list[int] = []
        for tok in raw.replace(",", " ").split():
            tok = tok.strip()
            if not tok:
                continue
            if tok.isdecimal():
                idx = int(tok)
                if idx not in by_idx:
                    raise ValueError(f"Requested GPU index {idx} not found in inventory {sorted(by_idx)}")
                if idx not in out:
                    out.append(idx)
            elif tok.startswith("GPU-"):
                matches = [u for u in by_uuid if u.startswith(tok)]
                if len(matches) != 1:
                    raise ValueError(f"Ambiguous or missing GPU UUID token {tok!r}")
                idx = by_uuid[matches[0]]
                if idx not in out:
                    out.append(idx)
            else:
                raise ValueError(f"Unsupported GPU selector token {tok!r}")
        return out

    req_str = (requested or "").strip()
    if req_str and req_str.lower() != "auto":
        candidates = _resolve_tokens(req_str)
    else:
        visible = environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if visible:
            if visible.lower() in ("none", "nodevfiles", "-1"):
                return []
            candidates = _resolve_tokens(visible)
        else:
            candidates = sorted(by_idx)

    effective_check_lock = (gpus_inventory is None) if check_lock is None else bool(check_lock)
    return [
        idx
        for idx in candidates
        if int(by_idx[idx]["memory_used_mib"]) < int(max_used_mib)
        and (not effective_check_lock or is_gpu_lock_free(idx))
    ]


class GpuLease:
    """Exclusive physical GPU lock + idle VRAM check + DEVICE.json / RESOURCE_RELEASE.json writer."""

    def __init__(
        self,
        gpu_idx: int,
        out_dir: Path,
        *,
        max_used_mib: int | None = None,
        strict_cuda_visible: bool = True,
        wait_timeout_s: float = 30.0,
        poll_interval_s: float = 1.0,
    ) -> None:
        self.gpu_idx = int(gpu_idx)
        self.out_dir = Path(out_dir)
        self.max_used_mib = int(os.environ.get("MULTIH20_MAX_USED_MIB", "1024")) if max_used_mib is None else int(max_used_mib)
        self.strict_cuda_visible = bool(strict_cuda_visible)
        self.wait_timeout_s = max(0.0, float(wait_timeout_s))
        self.poll_interval_s = max(0.05, float(poll_interval_s))
        self.host = os.uname().nodename
        self.info_before: dict[str, Any] = {}
        self.fd: int | None = None
        self.started_at = utc_now()
        self.torch_device = "cuda:0"

    def __enter__(self) -> GpuLease:
        info = nvidia_smi_query(self.gpu_idx)
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if self.strict_cuda_visible:
            if visible not in (str(self.gpu_idx), str(info["uuid"])):
                raise RuntimeError(
                    f"CUDA_VISIBLE_DEVICES={visible!r} must equal physical gpu_idx={self.gpu_idx} "
                    f"or uuid={info['uuid']} before torch load"
                )
            self.torch_device = "cuda:0"
        elif visible:
            parts = [p.strip() for p in visible.split(",") if p.strip()]
            if str(self.gpu_idx) in parts:
                self.torch_device = f"cuda:{parts.index(str(self.gpu_idx))}"
            elif str(info["uuid"]) in parts:
                self.torch_device = f"cuda:{parts.index(str(info['uuid']))}"
            else:
                self.torch_device = "cuda:0"
        else:
            self.torch_device = f"cuda:{self.gpu_idx}"

        t_start = time.monotonic()
        deadline = t_start + self.wait_timeout_s
        lock_path = str(gpu_lock_path(self.gpu_idx))
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError as exc:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    os.close(fd)
                    raise RuntimeError(
                        f"Could not acquire GPU lock {lock_path} within {self.wait_timeout_s:.1f}s"
                    ) from exc
                time.sleep(min(self.poll_interval_s, rem))

        try:
            info = nvidia_smi_query(self.gpu_idx)
            while int(info["memory_used_mib"]) >= self.max_used_mib:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    waited = time.monotonic() - t_start
                    raise RuntimeError(
                        f"GPU {self.host}:{self.gpu_idx} ({info['name']}) busy: "
                        f"{info['memory_used_mib']} MiB >= {self.max_used_mib} MiB (waited {waited:.1f}s)"
                    )
                time.sleep(min(self.poll_interval_s, rem))
                info = nvidia_smi_query(self.gpu_idx)
        except Exception:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)
            raise

        self.fd = fd
        self.info_before = info

        self.out_dir.mkdir(parents=True, exist_ok=True)
        device_payload = {
            "host": self.host,
            **info,
            "cuda_visible_devices": visible,
            "torch_device": self.torch_device,
            "started_at": self.started_at,
        }
        (self.out_dir / "DEVICE.json").write_text(json.dumps(device_payload, indent=2) + "\n", encoding="utf-8")
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        info_after: dict[str, Any] = {}
        try:
            info_after = nvidia_smi_query(self.gpu_idx)
        except Exception:
            pass
        release = {
            "host": self.host,
            "gpu_index": self.gpu_idx,
            "gpu_name": self.info_before.get("name"),
            "gpu_uuid": self.info_before.get("uuid"),
            "started_at": self.started_at,
            "released_at": utc_now(),
            "memory_used_mib_before": self.info_before.get("memory_used_mib"),
            "memory_used_mib_after": info_after.get("memory_used_mib"),
            "status": "error" if exc_type is not None else "released_cleanly",
            "error": None if exc_type is None else repr(exc_val),
        }
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "RESOURCE_RELEASE.json").write_text(json.dumps(release, indent=2) + "\n", encoding="utf-8")
        if self.fd is not None:
            try:
                fcntl.flock(self.fd, fcntl.LOCK_UN)
            finally:
                os.close(self.fd)
                self.fd = None


def verify_zero_offload(pipe: Any, components: tuple[str, ...] = ("vae", "text_encoder", "transformer")) -> dict[str, Any]:
    """Assert zero Accelerate CPU offload hooks and 100% CUDA-resident weights."""
    all_hooks = getattr(pipe, "_all_hooks", None)
    if all_hooks:
        raise RuntimeError(f"Expected zero Accelerate offload hooks, found pipe._all_hooks={all_hooks}")

    comp_info: dict[str, dict[str, Any]] = {}
    for name in components:
        mod = getattr(pipe, name, None)
        if mod is None:
            continue
        hf_hooks = [sub_name or name for sub_name, sub_mod in mod.named_modules() if hasattr(sub_mod, "_hf_hook")]
        if hf_hooks:
            raise RuntimeError(f"Component {name} has Accelerate _hf_hook on: {hf_hooks[:5]}")
        total_params = 0
        non_cuda = 0
        for p in mod.parameters():
            total_params += 1
            if p.device.type != "cuda":
                non_cuda += 1
        if non_cuda > 0:
            raise RuntimeError(f"Component {name} has {non_cuda}/{total_params} non-CUDA parameters")
        comp_info[name] = {"param_tensors": total_params, "non_cuda_params": non_cuda, "hf_hooks": 0}
    return {"zero_offload_verified": True, "components": comp_info}
