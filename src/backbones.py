"""Lazy backbone loaders (CLIP via open_clip, DINOv2 via torch.hub).

All loaders return frozen eval-mode models; nothing here trains weights.
Importing this module does NOT require torch/open_clip -- imports happen in
the loader functions so scripts like gen_matrix/prepare_data stay light.
"""

from __future__ import annotations

from functools import lru_cache

_CACHE: dict = {}


def resolve_device(device: str = "auto") -> str:
    """Resolve 'auto' to cuda:0 > mps > cpu (requires torch)."""
    import torch

    if device and str(device).lower() != "auto":
        return str(device)
    if torch.cuda.is_available():
        return "cuda:0"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_clip(model_name: str = "ViT-B-16", pretrained: str = "laion2b_s34b_b88k", device: str = "auto"):
    """Return (model, preprocess, tokenizer, device) using open_clip."""
    import open_clip

    dev = resolve_device(device)
    key = ("clip", model_name, pretrained, dev)
    if key not in _CACHE:
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=dev
        )
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        tokenizer = open_clip.get_tokenizer(model_name)
        _CACHE[key] = (model, preprocess, tokenizer)
    model, preprocess, tokenizer = _CACHE[key]
    return model, preprocess, tokenizer, dev


def load_dinov2(hub_name: str = "dinov2_vits14", device: str = "auto"):
    """Return (model, device) for a DINOv2 ViT via torch.hub (frozen)."""
    import torch
    from pathlib import Path

    dev = resolve_device(device)
    key = ("dinov2", hub_name, dev)
    if key not in _CACHE:
        repo_dir = Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"
        if repo_dir.is_dir():
            # Use the cached checkout directly: torch.hub.load with
            # "facebookresearch/dinov2" queries GitHub for the default ref in
            # _parse_repo_info, which is flaky on restricted networks and
            # aborts runs that already have the repo and weights cached.
            model = torch.hub.load(str(repo_dir), hub_name, source="local")
        else:
            model = torch.hub.load("facebookresearch/dinov2", hub_name)
        model.eval()
        model.to(dev)
        for p in model.parameters():
            p.requires_grad_(False)
        _CACHE[key] = model
    return _CACHE[key], dev


def clear_cache() -> None:
    _CACHE.clear()
