"""MATA: Multi-scale Adaptive Text-Aligned anomaly detection (`ours`).

Pipeline:
  1. Global CLIP text alignment (normal vs defective prompts) -> image score.
  2. Dense localization:
       - multi-scale masked-window CLIP patch-text alignment (2x2/3x3 windows
         plus the image scale, combined by harmonic mean)
       - DINOv2 patch memory bank from the `shot` normal images (few-shot only)
  3. Fusion of global/local image scores and the two anomaly maps.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .base import AnomalyMethod

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def _minmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    lo, hi = float(np.min(x)), float(np.max(x))
    if not np.isfinite(lo) or not np.isfinite(hi):
        raise ValueError("non-finite values in scores")
    if hi - lo < 1e-12:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def _sigmoid(x: np.ndarray, center: float, scale: float) -> np.ndarray:
    """Fixed-calibration sigmoid used by the non-transductive image score."""
    z = (np.asarray(x, dtype=np.float64) - float(center)) / float(scale)
    z = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


class OurMethod(AnomalyMethod):
    name = "ours"
    requires_fit = True

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        hp = self.train_cfg.get("ours", {})
        self.hp = dict(hp)
        self.image_size = int(self.train_cfg.get("image_size", 448))
        self.eval_size = int(self.train_cfg.get("eval_size", 256))

        self._clip_model = None
        self._clip_preprocess = None
        self._clip_tokenizer = None
        self._resolved_device = None
        self._pos_proto = None
        self._neg_proto = None
        self.bank = None
        self._warning_dense = False

    # ------------------------------------------------------------------ models
    def _ensure_clip(self) -> None:
        if self._clip_model is None:
            from src import backbones

            model, preprocess, tokenizer, dev = backbones.load_clip(
                self.hp.get("clip_model", "ViT-B-16"),
                self.hp.get("clip_pretrained", "laion2b_s34b_b88k"),
                self.device,
            )
            self._clip_model, self._clip_preprocess, self._clip_tokenizer = model, preprocess, tokenizer
            self._resolved_device = dev

    def _ensure_dino(self):
        from src import backbones

        model, dev = backbones.load_dinov2(self.hp.get("dino_hub", "dinov2_vits14"), self.device)
        self._resolved_device = dev
        return model, dev

    def _text_prototypes(self):
        import torch
        import torch.nn.functional as F

        self._ensure_clip()
        if self._pos_proto is None:
            display = self.category.replace("_", " ")
            if self.hp.get("prompt_ensemble", "cpe") == "cpe":
                # Same compositional prompt ensemble (state words x templates)
                # as the WinCLIP baseline, so the text side is identical across
                # methods (see src/methods/winclip.py).
                from .winclip import _build_texts
                pos_texts, neg_texts = _build_texts(display)
            else:
                pos_texts = [t.format(display) for t in self.hp["prompt_templates_positive"]]
                neg_texts = [t.format(display) for t in self.hp["prompt_templates_negative"]]
            tokens = self._clip_tokenizer(pos_texts + neg_texts).to(self._resolved_device)
            with torch.no_grad():
                emb = self._clip_model.encode_text(tokens).float()
                emb = F.normalize(emb, dim=-1)
            pos = F.normalize(emb[: len(pos_texts)].mean(dim=0), dim=-1)
            neg = F.normalize(emb[len(pos_texts):].mean(dim=0), dim=-1)
            self._pos_proto, self._neg_proto = pos, neg
        return self._pos_proto, self._neg_proto

    # ------------------------------------------------------------------- fit
    def fit(self, train_normal_files: list[str], data_root: Path) -> None:
        self.train_files = list(train_normal_files)
        self.bank = None
        if self.shot <= 0:
            return
        import torch
        import torch.nn.functional as F

        rng = torch.Generator().manual_seed(self.seed)
        torch.manual_seed(self.seed)
        model, dev = self._ensure_dino()
        images = [Image.open(Path(data_root) / rel).convert("RGB") for rel in self.train_files]
        chunks = []
        with torch.no_grad():
            for i in range(0, len(images), 8):
                tokens = self._dino_tokens(model, dev, images[i:i + 8])  # (b, N, C) on cpu
                chunks.append(tokens.reshape(-1, tokens.shape[-1]))
        bank = torch.cat(chunks, dim=0).float()
        max_patches = int(self.hp.get("bank_max_patches", 20000))
        if bank.shape[0] > max_patches:
            perm = torch.randperm(bank.shape[0], generator=rng)[:max_patches]
            bank = bank[perm]
        self.bank = F.normalize(bank, dim=-1).to(dev)

    def _dino_tokens(self, model, dev, images):
        import torch
        import torch.nn.functional as F
        from torchvision import transforms

        size = max(14, (self.image_size // 14) * 14)
        tf = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])
        batch = torch.stack([tf(im) for im in images]).to(dev)
        with torch.no_grad():
            out = model.forward_features(batch)
            if isinstance(out, dict):
                tokens = out.get("x_norm_patchtokens")
            else:
                tokens = out
            if tokens is None or tokens.ndim != 3:
                raise RuntimeError(
                    f"unexpected DINOv2 forward_features output; expected dict with "
                    f"'x_norm_patchtokens', got {type(out)}"
                )
            tokens = F.normalize(tokens.float(), dim=-1)
        return tokens.cpu()

    # --------------------------------------------------------------- predict
    def predict(self, test_entries: list[dict], data_root: Path) -> dict:
        images = [Image.open(Path(data_root) / e["file"]).convert("RGB") for e in test_entries]
        hw = (self.eval_size, self.eval_size)

        global_scores = self._clip_global_scores(images)
        clip_maps = self._clip_dense_maps(images, hw)
        dino_maps = self._dino_anomaly_maps(images, hw) if self.bank is not None else None

        weight = float(self.hp.get("fuse_global_weight", 0.5))
        if clip_maps is not None and dino_maps is not None:
            maps = weight * _minmax(clip_maps) + (1.0 - weight) * _minmax(dino_maps)
        elif clip_maps is not None:
            maps = _minmax(clip_maps)
        elif dino_maps is not None:
            maps = _minmax(dino_maps)
        else:
            # Fallback when no dense branch is available (e.g. a visual tower
            # that exposes no token-level internals): constant map from the
            # global score.
            maps = np.repeat(_minmax(global_scores)[:, None, None], hw[0] * hw[1], axis=2).reshape(-1, *hw)

        maps = np.asarray(maps, dtype=np.float32)
        if not np.all(np.isfinite(maps)):
            raise ValueError("non-finite anomaly maps")
        if not np.all(np.isfinite(global_scores)):
            raise ValueError("non-finite global scores")

        if dino_maps is None:
            image_scores = global_scores.astype(np.float64)
        elif str(self.hp.get("image_score_mode", "batch_minmax")).lower() == "fixed_sigmoid":
            # Non-transductive image score: local peak on the RAW distance map
            # (no test-batch statistics) + fixed sigmoid calibration fitted once
            # on the calibration setting (MVTec AD, k=1, seed 42); see also
            # scripts/_norm_raw_img.py and Appendix C.
            if clip_maps is not None:
                raw_maps = weight * np.asarray(clip_maps, dtype=np.float32) \
                    + (1.0 - weight) * np.asarray(dino_maps, dtype=np.float32)
            else:
                raw_maps = np.asarray(dino_maps, dtype=np.float32)
            local_scores = self._local_score(raw_maps)
            cal = self.hp.get("image_fixed_sigmoid", {}) or {}
            g_n = _sigmoid(global_scores, cal.get("g_center", 0.0), cal.get("g_scale", 1.0))
            l_n = _sigmoid(local_scores, cal.get("local_center", 0.0), cal.get("local_scale", 1.0))
            img_weight = float(cal.get("alpha", 0.5))
            image_scores = img_weight * g_n + (1.0 - img_weight) * l_n
        else:
            local_scores = self._local_score(maps)
            img_weight = float(self.hp.get("image_global_weight", weight))
            image_scores = img_weight * _minmax(global_scores) + (1.0 - img_weight) * _minmax(local_scores)

        return {
            "image_scores": np.asarray(image_scores, dtype=np.float32),
            "anomaly_maps": maps,
        }

    def _local_score(self, maps: np.ndarray) -> np.ndarray:
        """Image-level local anomaly score: max or top-k% mean of each map."""
        flat = maps.reshape(maps.shape[0], -1)
        if str(self.hp.get("image_score", "topk")).lower() == "max":
            return flat.max(axis=1)
        topk_frac = float(self.hp.get("local_topk_frac", 0.02))
        k = max(1, int(flat.shape[1] * topk_frac))
        return np.sort(flat, axis=1)[:, -k:].mean(axis=1)

    # ------------------------------------------------------------- pieces
    def _clip_global_scores(self, images: list[Image.Image]) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        self._ensure_clip()
        pos, neg = self._text_prototypes()
        out = []
        bs = 16
        for i in range(0, len(images), bs):
            batch = torch.stack([self._clip_preprocess(im) for im in images[i:i + bs]]).to(self._resolved_device)
            with torch.no_grad():
                feats = F.normalize(self._clip_model.encode_image(batch).float(), dim=-1)
                scores = (feats @ neg) - (feats @ pos)
            out.append(scores.cpu().numpy())
        return np.concatenate(out, axis=0).astype(np.float64)

    def _clip_dense_maps(self, images: list[Image.Image], hw: tuple[int, int]):
        """Text-aligned multi-scale window anomaly maps (frozen CLIP encoder).

        Mirrors the zero-shot segmentation branch of WinCLIP (Sec. 4.2 AS),
        which our sweep identified as the usable dense text alignment (raw
        patch-token scores are near-random, cf. WinCLIP paper Table 8). For the
        native patch grid of the CLIP visual tower:

        - masked windows x * w_ij of 2x2 and 3x3 patches (stride 1 patch) are
          embedded by the frozen visual encoder with the masked-out patch
          tokens dropped (only class token + window tokens are forwarded);
        - every window embedding is scored against the normal/anomaly text
          prototypes, p_ij = sigmoid(dense_window_scale * <z_ij, neg - pos>);
        - each patch takes the harmonic mean of the scores of the windows that
          cover it (WinCLIP eq. 3), and the image-scale (class-token) score is
          averaged in as the third scale;
        - the patch-grid map is bilinear-upsampled to ``hw``.

        Returns (N, H, W) float32 or None if the installed open_clip visual
        tower cannot expose token-level internals (caller falls back).
        """
        import torch
        import torch.nn.functional as F

        self._ensure_clip()
        pos, neg = self._text_prototypes()
        dev = self._resolved_device
        direction = (neg - pos).to(dev).float()  # (C,)
        dense_scale = float(self.hp.get("dense_window_scale", 3.0))
        vision = self._clip_model.visual
        proj = getattr(vision, "proj", None)
        blocks = getattr(getattr(vision, "transformer", None), "resblocks", None)
        if proj is None or blocks is None or not hasattr(vision, "conv1"):
            if not self._warning_dense:
                print("[ours] dense CLIP window extraction unavailable; using global-score fallback for maps")
                self._warning_dense = True
            return None
        ln_pre = getattr(vision, "ln_pre", None)
        ln_post = getattr(vision, "ln_post", None)

        def _project(z):
            if isinstance(proj, torch.nn.Module):
                return proj(z)
            return z @ proj.to(device=dev, dtype=torch.float32)

        out = []
        bs = 8
        with torch.no_grad():
            for i in range(0, len(images), bs):
                batch = torch.stack([self._clip_preprocess(im) for im in images[i:i + bs]]).to(dev)
                dtype = next(vision.parameters()).dtype
                x = vision.conv1(batch)  # (B, C, g, g)
                b, c, gh, gw = x.shape
                if gh != gw:
                    return None
                side = gh
                n = side * side
                x = x.reshape(b, c, n).permute(0, 2, 1)  # (B, N, C)

                pos_emb = vision.positional_embedding.to(dtype)
                cls_base = vision.class_embedding.to(dtype).reshape(1, 1, -1).expand(b, 1, -1)
                if pos_emb.shape[0] == n + 1:
                    cls_tok = cls_base + pos_emb[:1]
                    pos_patch = pos_emb[1:]
                elif pos_emb.shape[0] == n:
                    cls_tok = cls_base
                    pos_patch = pos_emb
                else:
                    return None
                patch_tok = x + pos_patch
                if ln_pre is not None:
                    cls_tok = ln_pre(cls_tok)
                    patch_tok = ln_pre(patch_tok)

                # Image-scale score (class token of the full image).
                pooled = vision(batch)
                pooled = pooled[0] if isinstance(pooled, (tuple, list)) else pooled
                pooled_n = F.normalize(pooled.float(), dim=-1)
                gprob = torch.sigmoid(dense_scale * (pooled_n @ direction))  # (B,)
                maps = [gprob[:, None].expand(b, n)]

                grid_ids = torch.arange(n, device=dev, dtype=torch.float32).reshape(1, 1, side, side)
                for k in (2, 3):
                    idx = F.unfold(grid_ids, kernel_size=k, stride=1)[0].long().T.contiguous()  # (L, k*k)
                    l = idx.shape[0]
                    probs = torch.empty(b * l, device=dev, dtype=torch.float32)
                    flat = torch.arange(b * l, device=dev)
                    for s in range(0, b * l, 512):
                        ids = flat[s:s + 512]
                        bi, wi = ids // l, ids % l
                        seq = torch.cat([cls_tok[bi], patch_tok[bi.unsqueeze(1), idx[wi]]], dim=1)
                        for blk in blocks:
                            seq = blk(seq)
                        z = seq[:, 0]
                        if ln_post is not None:
                            z = ln_post(z)
                        z = F.normalize(_project(z.float()), dim=-1)
                        probs[s:s + ids.numel()] = torch.sigmoid(dense_scale * (z @ direction))
                    probs = probs.reshape(b, l)
                    inv = 1.0 / probs.clamp_min(1e-6)
                    inv_fold = inv.reshape(b, l, 1).expand(b, l, k * k).permute(0, 2, 1).contiguous()
                    inv_sum = F.fold(inv_fold, output_size=(side, side), kernel_size=k, stride=1)[:, 0]
                    ones = torch.ones(b, l, k * k, device=dev, dtype=inv.dtype).permute(0, 2, 1).contiguous()
                    cnt = F.fold(ones, output_size=(side, side), kernel_size=k, stride=1)[:, 0]
                    maps.append((cnt / inv_sum.clamp_min(1e-9)).reshape(b, n))

                tile_map = (maps[0] + maps[1] + maps[2]) / 3.0
                dense = F.interpolate(
                    tile_map.reshape(-1, 1, side, side), size=hw, mode="bilinear", align_corners=False
                )[:, 0]
                out.append(dense.cpu().numpy())
        return np.concatenate(out, axis=0).astype(np.float32)

    def _visual_tokens(self, pixel_values):
        import torch

        visual = self._clip_model.visual
        try:
            def _project(tokens):
                # Visual block width (768 for ViT-B/16) -> CLIP embedding width (512)
                # via visual.proj, so patch tokens live in the same space as text.
                proj = getattr(visual, "proj", None)
                if proj is None:
                    return tokens
                if isinstance(proj, torch.nn.Module):
                    return proj(tokens)
                if torch.is_tensor(proj):
                    return tokens @ proj.to(dtype=tokens.dtype, device=tokens.device)
                return tokens

            with torch.no_grad():
                # open_clip 4.x VisionTransformer: output_tokens=True makes
                # visual(x) return (pooled, patch tokens).
                if hasattr(visual, "output_tokens"):
                    prev = visual.output_tokens
                    visual.output_tokens = True
                    try:
                        out = visual(pixel_values)
                    finally:
                        visual.output_tokens = prev
                    if isinstance(out, (tuple, list)) and len(out) == 2:
                        tokens = out[1]
                        if torch.is_tensor(tokens) and tokens.ndim == 3:
                            n = int(tokens.shape[1])
                            side = int(round(n ** 0.5))
                            if side * side == n:
                                return _project(tokens)  # open_clip 4.x returns patch tokens only
                            if n > 1 and int(round((n - 1) ** 0.5)) ** 2 == n - 1:
                                return _project(tokens[:, 1:, :])  # older variants keep the cls token
                    return None
                # timm-based trunk fallback (older open_clip)
                trunk = getattr(visual, "trunk", None)
                feats = None
                if trunk is not None and hasattr(trunk, "forward_features"):
                    feats = trunk.forward_features(pixel_values)
                elif hasattr(visual, "forward_features"):
                    feats = visual.forward_features(pixel_values)
                if isinstance(feats, dict):
                    feats = feats.get("x_norm_patchtokens", feats.get("x"))
                if feats is None or getattr(feats, "ndim", 0) != 3:
                    return None
                owner = trunk if trunk is not None else visual
                n_prefix = int(getattr(owner, "num_prefix_tokens", 1))
                tokens = feats[:, n_prefix:, :]
                if tokens.shape[1] <= 0:
                    return None
                return _project(tokens)
        except Exception:
            return None

    def _dino_anomaly_maps(self, images: list[Image.Image], hw: tuple[int, int]) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        model, dev = self._ensure_dino()
        bank = self.bank.to(dev)
        maps = []
        bs = 8
        with torch.no_grad():
            for i in range(0, len(images), bs):
                tokens = self._dino_tokens(model, dev, images[i:i + bs])  # (b, N, C) cpu
                b, n, c = tokens.shape
                side = int(round(n ** 0.5))
                if side * side != n:
                    raise RuntimeError(f"DINOv2 token count {n} is not a square")
                flat = tokens.reshape(-1, c).to(dev)
                max_sim = torch.empty(flat.shape[0], device=dev)
                chunk = 2048
                for s in range(0, flat.shape[0], chunk):
                    sims = flat[s:s + chunk] @ bank.T
                    max_sim[s:s + chunk] = sims.max(dim=1).values
                anomaly = (1.0 - max_sim).reshape(b, 1, side, side)
                up = F.interpolate(anomaly, size=hw, mode="bilinear", align_corners=False)
                maps.append(up[:, 0].cpu().numpy())
        return np.concatenate(maps, axis=0).astype(np.float32)
