"""Baseline implementations for Paper 3.

- PatchCoreBaseline: implemented in-repo on frozen DINOv2 ViT-S/14 patch tokens
  with greedy coreset + kNN distance (same feature family as `ours`' structure
  branch so the comparison isolates the fusion/adaptation, not the backbone).
  Deviations from the original WRN-101 implementation are documented in
  docs/protocol.md and must be reported in the paper.
- WinCLIPBaseline lives in src/methods/winclip.py (open_clip ViT-B-16-plus-240).
- APRIL-GAN: official-code wrapper is still pending; instantiating it raises
  with the official repository pointer so the queue fails fast instead of
  silently producing placeholder scores.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .base import AnomalyMethod


class PatchCoreBaseline(AnomalyMethod):
    """PatchCore: greedy-coreset memory bank of normal patch features + kNN."""

    name = "patchcore"
    requires_fit = True

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        hp = self.train_cfg.get("patchcore", {})
        self.hp = dict(hp)
        self.image_size = max(14, (int(hp.get("image_size", self.train_cfg.get("image_size", 448))) // 14) * 14)
        self.eval_size = int(self.train_cfg.get("eval_size", 256))
        self.model = None
        self.dev = None
        self.bank = None
        self.coreset_size = 0

    def _dino(self):
        if self.model is None:
            from src import backbones

            self.model, self.dev = backbones.load_dinov2(self.hp.get("dino_hub", "dinov2_vits14"), self.device)
        return self.model, self.dev

    def _patch_tokens(self, images: list[Image.Image]):
        import torch
        from torchvision import transforms

        model, dev = self._dino()
        tf = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])
        out = []
        with torch.no_grad():
            for i in range(0, len(images), 8):
                batch = torch.stack([tf(im) for im in images[i:i + 8]]).to(dev)
                feats = model.forward_features(batch)
                if isinstance(feats, dict):
                    tokens = feats.get("x_norm_patchtokens")
                else:
                    tokens = feats
                if tokens is None or tokens.ndim != 3:
                    raise RuntimeError("unexpected DINOv2 forward_features output")
                out.append(tokens.float().cpu())
        return torch.cat(out, dim=0)  # (B, N, C)

    @staticmethod
    def _greedy_coreset(feats, m: int, seed: int, device: str):
        """Greedy k-center coreset selection of m rows from (N, D) `feats`."""
        import torch

        n = int(feats.shape[0])
        m = max(1, min(int(m), n))
        if m == n:
            return feats.to(device)
        x = feats.to(device)
        g = torch.Generator().manual_seed(int(seed))
        first = int(torch.randint(0, n, (1,), generator=g).item())
        selected = [first]
        min_dist = torch.cdist(x, x[first:first + 1]).squeeze(1)
        for _ in range(m - 1):
            nxt = int(torch.argmax(min_dist).item())
            selected.append(nxt)
            d = torch.cdist(x, x[nxt:nxt + 1]).squeeze(1)
            min_dist = torch.minimum(min_dist, d)
        idx = torch.tensor(selected, dtype=torch.long, device=device)
        return x.index_select(0, idx)

    def fit(self, train_normal_files: list[str], data_root: Path) -> None:
        import torch

        images = [Image.open(Path(data_root) / rel).convert("RGB") for rel in train_normal_files]
        tokens = self._patch_tokens(images)
        b, n, c = tokens.shape
        feats = tokens.reshape(-1, c).float()
        max_patches = int(self.hp.get("max_patches", 20000))
        if feats.shape[0] > max_patches:
            g = torch.Generator().manual_seed(self.seed)
            idx = torch.randperm(feats.shape[0], generator=g)[:max_patches]
            feats = feats.index_select(0, idx)
        ratio = float(self.hp.get("coreset_ratio", 0.1))
        m = max(1, int(round(feats.shape[0] * ratio)))
        self.coreset_size = m
        self.bank = self._greedy_coreset(feats, m, self.seed, self._dino()[1])

    def predict(self, test_entries: list[dict], data_root: Path) -> dict:
        import torch
        import torch.nn.functional as F

        if self.bank is None:
            raise RuntimeError("PatchCoreBaseline.predict called before fit")
        _, dev = self._dino()
        images = [Image.open(Path(data_root) / e["file"]).convert("RGB") for e in test_entries]
        tokens = self._patch_tokens(images)
        b, n, c = tokens.shape
        side = int(round(n ** 0.5))
        if side * side != n:
            raise RuntimeError(f"PatchCore: token count {n} is not a square patch grid")
        bank = self.bank.to(dev)
        k = max(1, min(int(self.hp.get("num_neighbors", 1)), int(bank.shape[0])))
        flat = tokens.reshape(-1, c).to(dev)
        dists = torch.empty(flat.shape[0], device=dev, dtype=torch.float32)
        with torch.no_grad():
            for s in range(0, flat.shape[0], 2048):
                chunk = flat[s:s + 2048]
                d = torch.cdist(chunk, bank)
                vals = d.topk(k, largest=False).values.mean(dim=1)
                dists[s:s + chunk.shape[0]] = vals
            maps = dists.reshape(b, 1, side, side)
            maps = F.interpolate(maps, size=(self.eval_size, self.eval_size), mode="bilinear", align_corners=False)
        maps_np = maps.squeeze(1).float().cpu().numpy().astype(np.float32)
        flat_maps = maps_np.reshape(b, -1)
        mode = str(self.hp.get("image_score", "max")).lower()
        if mode == "topk":
            frac = float(self.hp.get("image_topk_frac", 0.01))
            kk = max(1, int(frac * flat_maps.shape[1]))
            image_scores = np.sort(flat_maps, axis=1)[:, -kk:].mean(axis=1)
        else:
            image_scores = flat_maps.max(axis=1)
        return {"image_scores": image_scores.astype(np.float32), "anomaly_maps": maps_np}


class _BaselinePlaceholder(AnomalyMethod):
    repo = ""
    requires_fit = False

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        raise NotImplementedError(
            f"baseline '{self.name}' is not wired yet. Wrap the official implementation "
            f"({self.repo}) in src/methods/baselines.py and return "
            "image_scores + anomaly_maps from predict()."
        )


class AprilGanBaseline(_BaselinePlaceholder):
    name = "april_gan"
    repo = "official APRIL-GAN implementation (verify link before use)"
