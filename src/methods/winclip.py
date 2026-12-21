"""WinCLIP baseline (zero-shot) on open_clip ``ViT-B-16-plus-240``.

Faithful to the released reproduction (mala-lab/WinCLIP, used for WinCLIP
numbers in InCTRL CVPR'24) for the image-level zero-shot classifier:

- prompt ensembles: 7 normal states x 22 templates and 4 anomaly states x 22
  templates (verbatim from their ``main.py``), class means L2-normalised;
- input: short-edge square tiling with 80% stride along the longer edge (their
  dataset ``tile_image``), each tile resized 240x240 with ImageNet/CLIP stats;
- tile score: softmax(100 * cos(image_tile, [normal, anomaly]))[anomaly];
- image score: mean of tile scores.

Checkpoint: the reproduction expects ``vit_b_16_plus_240-laion400m_e31-8fb26589.pt``
(original open_clip checkpoint). We use the equivalent LAION-400M e31 weights
of ``ViT-B-16-plus-240`` from the open_clip 4.3 zoo (same architecture/weights;
the converted state_dict loads into the WinCLIP reproduction model with 0
missing keys).

Dense maps (needed for pixel AUROC/AUPRO in our protocol) follow the paper's
zero-shot segmentation branch (Sec. 4.2, "AS"): multi-scale masked windows on
the 15x15 patch grid (2x2 and 3x3 patch scales, stride 1 patch) plus the
image-scale (class-token) score. Each masked window image ``x * w_ij`` is
embedded by the frozen CLIP visual encoder -- operationally the masked-out
patch tokens are dropped from the sequence, as suggested in the paper -- and
scored with the same two-class text softmax; the score of a window is given to
every patch it covers, and each patch takes the harmonic mean over the windows
covering it (paper eq. 3). The three scales are then averaged (1/3). Raw patch
token scores are *not* used: the paper reports them as a failed baseline
(Table 8, 22.4 pixel AUROC).

The paper gives no numeric softmax temperature tau (eq. 1). The window
softmax uses ``winclip.dense_prompt_scale`` (default 3.0, i.e. tau = 1/3):
the image-level scale 100 saturates the window probabilities and costs ~11
pixel-AUROC points (MVTec 15-class mean 0.701 at 100 vs 0.806-0.809 for any
scale in [1, 10]; see docs note in the commit message). The tile maps (15x15)
are bilinear-upsampled and averaged over overlapping tiles into the 256x256
evaluation canvas.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .base import AnomalyMethod

# Verbatim from mala-lab/WinCLIP main.py
_STATES_NORMAL = [
    "{}", "flawless {}", "perfect {}", "unblemished {}",
    "{} without flaw", "{} without defect", "{} without damage",
]
_STATES_ANOMALY = [
    "damaged {}", "{} with flaw", "{} with defect", "{} with damage",
]
_TEMPLATES = [
    "a cropped photo of the {}.",
    "a cropped photo of a {}.",
    "a close-up photo of a {}.",
    "a close-up photo of the {}.",
    "a bright photo of a {}.",
    "a bright photo of the {}.",
    "a dark photo of a {}.",
    "a dark photo of the {}.",
    "a jpeg corrupted photo of a {}.",
    "a jpeg corrupted photo of the {}.",
    "a blurry photo of the {}.",
    "a blurry photo of a {}.",
    "a photo of the {}.",
    "a photo of a {}.",
    "a photo of a small {}.",
    "a photo of the small {}.",
    "a photo of a large {}.",
    "a photo of the large {}.",
    "a photo of a {} for visual inspection.",
    "a photo of the {} for visual inspection.",
    "a photo of a {} for anomaly detection.",
    "a photo of the {} for anomaly detection.",
]

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def _build_texts(obj_name: str) -> tuple[list[str], list[str]]:
    normal_states = [s.format(obj_name) for s in _STATES_NORMAL]
    anomaly_states = [s.format(obj_name) for s in _STATES_ANOMALY]
    normal = [t.format(state) for state in normal_states for t in _TEMPLATES]
    anomaly = [t.format(state) for state in anomaly_states for t in _TEMPLATES]
    return normal, anomaly


def tile_boxes(width: int, height: int, stride_ratio: float = 0.8) -> list[tuple[int, int, int, int]]:
    """Square tiling along the longer edge (mala-lab/WinCLIP ``tile_image``)."""
    shorter = min(width, height)
    longer = max(width, height)
    if width == height:
        return [(0, 0, width, height)]
    stride = max(1, int(round(shorter * stride_ratio)))
    starts = list(range(0, longer, stride))
    boxes: list[tuple[int, int, int, int]] = []
    for pos in starts:
        start = max(0, longer - shorter) if pos + shorter >= longer else pos
        if width > height:
            box = (start, 0, start + shorter, shorter)
        else:
            box = (0, start, shorter, start + shorter)
        if box not in boxes:  # avoid duplicate final tile when starts overshoot
            boxes.append(box)
    return boxes


class WinCLIPBaseline(AnomalyMethod):
    name = "winclip"
    requires_fit = False

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        hp = self.train_cfg.get("winclip", {})
        self.hp = dict(hp)
        self.scale = float(hp.get("prompt_scale", 100.0))
        self.dense_scale = float(hp.get("dense_prompt_scale", 3.0))
        self.stride_ratio = float(hp.get("tile_stride_ratio", 0.8))
        self.eval_size = int(self.train_cfg.get("eval_size", 256))
        self.model = None
        self.dev = None
        self.tokenizer = None
        self.tf = None
        self.text_features = None

    def _ensure(self) -> None:
        if self.model is not None:
            return
        import torch
        from torchvision import transforms

        from src import backbones

        model, _, _, dev = backbones.load_clip(
            self.hp.get("clip_model", "ViT-B-16-plus-240"),
            self.hp.get("clip_pretrained", "laion400m_e31"),
            self.device,
        )
        self.model, self.dev = model, dev
        self.tf = transforms.Compose([
            transforms.Resize((240, 240), interpolation=transforms.InterpolationMode.BICUBIC, antialias=None),
            transforms.CenterCrop((240, 240)),
            transforms.ToTensor(),
            transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
        ])
        import open_clip

        self.tokenizer = open_clip.get_tokenizer(self.hp.get("clip_model", "ViT-B-16-plus-240"))
        self._build_text_features()

    def _build_text_features(self) -> None:
        import torch
        import torch.nn.functional as F

        normal, anomaly = _build_texts(self.category.replace("_", " "))
        tokens = self.tokenizer(normal + anomaly).to(self.dev)
        with torch.no_grad():
            emb = F.normalize(self.model.encode_text(tokens).float(), dim=-1)
            pos = F.normalize(emb[: len(normal)].mean(dim=0), dim=-1)
            neg = F.normalize(emb[len(normal):].mean(dim=0), dim=-1)
        self.text_features = torch.stack([pos, neg], dim=0)  # (2, 640)

    def _dense_text_map(self, batch, vision, tile_probs):
        """Zero-shot WinCLIP tile anomaly map, shape ``(B, N_patches)``.

        Multi-scale masked-window embedding as in the paper's zero-shot
        segmentation branch (Sec. 4.2): the visual encoder embeds each window
        ``x * w_ij`` (only the window's patch tokens plus the class token are
        forwarded), the window is scored with the two-class text softmax, and
        each patch takes the harmonic mean of the scores of the windows that
        cover it. Scales: 2x2 and 3x3 patches (stride 1 patch) plus the image
        scale (class-token probability ``tile_probs``); the three maps are
        averaged.
        """
        import torch
        import torch.nn.functional as F

        text_t = self.text_features.to(device=batch.device, dtype=torch.float32)
        dtype = next(vision.parameters()).dtype

        # Patch embeddings as in open_clip VisionTransformer._embeds (without
        # the transformer): keep class token and patch tokens separately.
        with torch.no_grad():
            x = vision.conv1(batch)  # (B, C, g, g)
            b, c, gh, gw = x.shape
            if gh != gw:
                raise RuntimeError(f"WinCLIP: expected square patch grid, got {gh}x{gw}")
            side = gh
            n = side * side
            x = x.reshape(b, c, n).permute(0, 2, 1)  # (B, N, C)

            pos = vision.positional_embedding.to(dtype)
            if pos.shape[0] == n + 1:
                pos_cls, pos_patch = pos[:1], pos[1:]
            elif pos.shape[0] == n:
                pos_cls, pos_patch = None, pos
            else:
                raise RuntimeError(f"WinCLIP: unexpected positional embedding shape {tuple(pos.shape)}")
            cls_tok = vision.class_embedding.to(dtype).reshape(1, 1, -1).expand(b, 1, -1)
            if pos_cls is not None:
                cls_tok = cls_tok + pos_cls
            patch_tok = x + pos_patch
            ln_pre = getattr(vision, "ln_pre", None)
            if ln_pre is not None:
                cls_tok = ln_pre(cls_tok)
                patch_tok = ln_pre(patch_tok)

            proj = getattr(vision, "proj", None)
            if proj is None:
                raise RuntimeError("WinCLIP: visual.proj missing")
            if isinstance(proj, torch.nn.Module):
                def _project(z):
                    return proj(z)
            else:
                proj_f = proj.to(device=batch.device, dtype=torch.float32)

                def _project(z):
                    return z @ proj_f

            ln_post = getattr(vision, "ln_post", None)
            blocks = vision.transformer.resblocks

            def _window_probs(seq):  # (M, k*k+1, C), class token first
                for blk in blocks:
                    seq = blk(seq)
                z = seq[:, 0]
                if ln_post is not None:
                    z = ln_post(z)
                z = F.normalize(_project(z.float()), dim=-1)
                return F.softmax(self.dense_scale * (z @ text_t.T), dim=-1)[:, 1]

            maps = [tile_probs.float()[:, None].expand(b, n)]
            grid_ids = torch.arange(n, device=batch.device, dtype=torch.float32).reshape(1, 1, side, side)
            for k in (2, 3):
                # Window top-left positions x k*k flattened patch indices, row-major.
                idx = F.unfold(grid_ids, kernel_size=k, stride=1)[0].long().T.contiguous()  # (L, k*k)
                l = idx.shape[0]
                probs = torch.empty(b * l, device=batch.device, dtype=torch.float32)
                flat = torch.arange(b * l, device=batch.device)
                for s in range(0, b * l, 512):
                    ids = flat[s:s + 512]
                    bi = ids // l
                    wi = ids % l
                    win_ids = idx[wi]  # (m, k*k)
                    seq = torch.cat([cls_tok[bi], patch_tok[bi.unsqueeze(1), win_ids]], dim=1)
                    probs[s:s + ids.numel()] = _window_probs(seq)
                probs = probs.reshape(b, l)
                inv = 1.0 / probs.clamp_min(1e-6)
                inv_fold = inv.reshape(b, l, 1).expand(b, l, k * k).permute(0, 2, 1).contiguous()
                inv_sum = F.fold(inv_fold, output_size=(side, side), kernel_size=k, stride=1)[:, 0]
                ones = torch.ones(b, l, k * k, device=batch.device, dtype=inv.dtype).permute(0, 2, 1).contiguous()
                cnt = F.fold(ones, output_size=(side, side), kernel_size=k, stride=1)[:, 0]
                maps.append((cnt / inv_sum.clamp_min(1e-9)).reshape(b, n))
            return (maps[0] + maps[1] + maps[2]) / 3.0

    def predict(self, test_entries: list[dict], data_root: Path) -> dict:
        import torch
        import torch.nn.functional as F

        self._ensure()
        n = len(test_entries)
        eval_h = eval_w = self.eval_size
        bicubic = getattr(Image, "Resampling", Image).BICUBIC

        # Flatten all tiles of all test images.
        tensors = []
        tile_index: list[tuple[int, tuple[int, int, int, int], tuple[int, int]]] = []
        for img_idx, entry in enumerate(test_entries):
            with Image.open(Path(data_root) / entry["file"]) as im:
                img = im.convert("RGB")
            w, h = img.size
            for box in tile_boxes(w, h, self.stride_ratio):
                tile = img.crop(box).resize((240, 240), bicubic)
                tensors.append(self.tf(tile))
                tile_index.append((img_idx, box, (w, h)))
        if not tensors:
            raise ValueError("WinCLIP: no tiles generated")

        vision = self.model.visual
        n_tiles = len(tensors)
        tile_feats = torch.empty(n_tiles, self.text_features.shape[1], device=self.dev)
        patch_probs_list = []
        side = None
        bs = 32
        with torch.no_grad():
            for start in range(0, n_tiles, bs):
                batch = torch.stack(tensors[start:start + bs]).to(self.dev)
                out = vision(batch)
                pooled = out[0] if isinstance(out, (tuple, list)) else out
                pooled_n = F.normalize(pooled.float(), dim=-1)
                tile_feats[start:start + batch.shape[0]] = pooled_n
                tile_probs = F.softmax(
                    self.dense_scale * (pooled_n @ self.text_features.float().T), dim=-1
                )[:, 1]
                patch_probs_list.append(self._dense_text_map(batch, vision, tile_probs).cpu())
        patch_probs = torch.cat(patch_probs_list, dim=0).numpy()  # (n_tiles, N_patches)
        n_tokens = patch_probs.shape[1]
        side = int(round(n_tokens ** 0.5))
        if side * side != n_tokens:
            raise RuntimeError(f"WinCLIP: patch token count {n_tokens} is not a square grid")

        # Image score: mean over tiles of softmax anomaly probability.
        tile_scores = torch.softmax(self.scale * (tile_feats @ self.text_features.T.float()), dim=-1)[:, 1]
        tile_scores = tile_scores.cpu().numpy()
        image_scores = np.zeros(n, dtype=np.float64)
        counts = np.zeros(n, dtype=np.float64)
        for t, (img_idx, _, _) in enumerate(tile_index):
            image_scores[img_idx] += tile_scores[t]
            counts[img_idx] += 1.0
        image_scores /= np.maximum(counts, 1.0)

        # Dense maps: stitch tile patch-probability maps onto the eval canvas.
        acc = np.zeros((n, eval_h, eval_w), dtype=np.float32)
        wsum = np.zeros((n, eval_h, eval_w), dtype=np.float32)
        for t, (img_idx, box, (w, h)) in enumerate(tile_index):
            x0, y0, x1, y1 = box
            sx = eval_w / float(w)
            sy = eval_h / float(h)
            tx0 = int(round(x0 * sx))
            ty0 = int(round(y0 * sy))
            tx1 = max(tx0 + 1, int(round(x1 * sx)))
            ty1 = max(ty0 + 1, int(round(y1 * sy)))
            tx1 = min(tx1, eval_w)
            ty1 = min(ty1, eval_h)
            m = torch.from_numpy(patch_probs[t]).float().reshape(1, 1, side, side)
            m = F.interpolate(m, size=(ty1 - ty0, tx1 - tx0), mode="bilinear", align_corners=False)[0, 0].numpy()
            acc[img_idx, ty0:ty1, tx0:tx1] += m
            wsum[img_idx, ty0:ty1, tx0:tx1] += 1.0
        maps = acc / np.maximum(wsum, 1.0)
        if not np.all(np.isfinite(maps)) or not np.all(np.isfinite(image_scores)):
            raise ValueError("WinCLIP produced non-finite scores/maps")
        return {"image_scores": image_scores.astype(np.float32), "anomaly_maps": maps.astype(np.float32)}
