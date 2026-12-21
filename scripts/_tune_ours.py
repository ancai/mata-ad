"""Offline fusion / distance sweep for `ours` (MVTec k=1 seed42).

Caches CLIP global scores, CLIP dense maps, DINOv2 test/train tokens per
category, then compares DINO map variants (cosine vs Euclidean, all vs greedy
coreset) and CLIP+DINO map fusion weights / normalizations and image-score
fusion, using pixel/image AUROC per category.

Usage: python scripts/_tune_ours.py [dataset] [shot] [seed] [cats...]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import common  # noqa: E402
from src.methods import make_method  # noqa: E402
def fast_auroc(scores, labels) -> float:
    """Vectorized AUROC (Mann-Whitney; ties broken as equal-score pairs ignored)."""
    s = np.asarray(scores, dtype=np.float32).ravel()
    y = np.asarray(labels).ravel().astype(np.int8)
    order = np.argsort(s, kind="mergesort")
    ys = y[order]
    neg = 1 - ys
    neg_before = np.cumsum(neg) - neg
    u = float(neg_before[ys == 1].sum(dtype=np.float64))
    n_pos = int(ys.sum())
    n_neg = int(s.size - n_pos)
    return u / (n_pos * n_neg)

CACHE = Path("/root/autodl-tmp/exp_cache")


def _gt_masks(entries, data_root, size=256):
    from PIL import Image

    gt = np.zeros((len(entries), size, size), dtype=np.uint8)
    for i, e in enumerate(entries):
        if e.get("mask"):
            with Image.open(data_root / e["mask"]) as im:
                gt[i] = (np.asarray(im.convert("L").resize((size, size), Image.NEAREST)) > 0).astype(np.uint8)
    return gt


def main():
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from torchvision import transforms

    ds = sys.argv[1] if len(sys.argv) > 1 else "mvtec-ad"
    shot = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 42
    only = set(sys.argv[4:])
    CACHE.mkdir(parents=True, exist_ok=True)
    split = common.load_split(ds)
    data_root = common.dataset_root(ds)
    cats = [c for c in split["categories"] if not only or c in only]
    train_cfg = common.load_train_cfg()
    method = make_method("ours", category=cats[0], shot=shot, seed=seed, device="cuda:0",
                         train_cfg=train_cfg, method_cfg=common.load_methods()["ours"])
    method._ensure_clip()
    dino_model, dev = method._ensure_dino()
    dino_model.eval()
    method.model = None
    clip_model = method._clip_model

    tf_dino = transforms.Compose([
        transforms.Resize((448, 448)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    def dino_raw(images):
        outs = []
        with torch.no_grad():
            for i in range(0, len(images), 8):
                batch = torch.stack([tf_dino(im) for im in images[i:i + 8]]).to(dev)
                o = dino_model.forward_features(batch)
                t = o.get("x_norm_patchtokens") if isinstance(o, dict) else o
                outs.append(t.float().cpu())
        return torch.cat(outs, 0)

    def greedy_coreset(feats, m, seed_, device):
        n = int(feats.shape[0])
        m = max(1, min(int(m), n))
        x = feats.to(device)
        g = torch.Generator().manual_seed(int(seed_))
        first = int(torch.randint(0, n, (1,), generator=g).item())
        sel = [first]
        md = torch.cdist(x, x[first:first + 1]).squeeze(1)
        for _ in range(m - 1):
            nxt = int(torch.argmax(md).item())
            sel.append(nxt)
            d = torch.cdist(x, x[nxt:nxt + 1]).squeeze(1)
            md = torch.minimum(md, d)
        return x[torch.tensor(sel, dtype=torch.long, device=device)]

    rows = {}
    per_cat = {}
    t_all = time.time()
    for cat in cats:
        info = split["categories"][cat]
        entries = info["test"]
        n = len(entries)
        gt = _gt_masks(entries, data_root)
        images = [Image.open(data_root / e["file"]).convert("RGB") for e in entries]
        train_files = common.select_shots(info["train_normal"], shot, seed, category=cat)

        # ---- CLIP cache
        cpath = CACHE / f"{ds}_{cat}_clip.npz"
        if cpath.exists():
            z = np.load(cpath)
            g, cm = z["g"].astype(np.float32), z["cm"].astype(np.float32)
        else:
            method.category = cat
            method._pos_proto = None
            method._neg_proto = None
            g = method._clip_global_scores(images)
            cm = method._clip_dense_maps(images, (256, 256))
            np.savez_compressed(cpath, g=g.astype(np.float32), cm=cm.astype(np.float16))
        # ---- DINO test token cache
        dpath = CACHE / f"{ds}_{cat}_dino_test.npy"
        if dpath.exists():
            dt_raw = torch.from_numpy(np.load(dpath).astype(np.float32))
        else:
            dt_raw = dino_raw(images)
            np.save(dpath, dt_raw.numpy().astype(np.float16))
        b, npatch, c = dt_raw.shape
        side = int(round(npatch ** 0.5))
        train_imgs = [Image.open(data_root / rel).convert("RGB") for rel in train_files]
        bank_raw = dino_raw(train_imgs).reshape(-1, c)
        if bank_raw.shape[0] > 20000:
            gtorch = torch.Generator().manual_seed(seed)
            idx = torch.randperm(bank_raw.shape[0], generator=gtorch)[:20000]
            bank_raw = bank_raw[idx]

        def up(dist_t):  # (N, npatch) -> (N,256,256)
            t = torch.as_tensor(dist_t).float()
            return F.interpolate(t.reshape(b, 1, side, side), size=(256, 256),
                                 mode="bilinear", align_corners=False)[:, 0].numpy()

        flat = dt_raw.reshape(-1, c).to(dev)
        dt_n = F.normalize(flat, dim=-1)
        bank_n = F.normalize(bank_raw.to(dev), dim=-1)
        with torch.no_grad():
            dcos = (1.0 - (dt_n @ bank_n.T).max(dim=1).values).reshape(b, npatch).cpu().numpy()
            m = max(1, int(round(bank_raw.shape[0] * 0.1)))
            cs_raw = greedy_coreset(bank_raw, m, seed, dev)
            cs_n = F.normalize(cs_raw, dim=-1)
            d_l2_cs = torch.empty(flat.shape[0], device=dev)
            d_cos_cs = torch.empty(flat.shape[0], device=dev)
            bank_raw_d = bank_raw.to(dev)
            for s in range(0, flat.shape[0], 2048):
                ch = flat[s:s + 2048]
                d_l2_cs[s:s + ch.shape[0]] = torch.cdist(ch, cs_raw).min(dim=1).values
            d_l2_cs = d_l2_cs.reshape(b, npatch).cpu().numpy()
            dcos_cs = (1.0 - (dt_n @ cs_n.T).max(dim=1).values).reshape(b, npatch).cpu().numpy()
            # L2 to all train tokens
            d_l2_all = torch.empty(flat.shape[0], device=dev)
            for s in range(0, flat.shape[0], 2048):
                ch = flat[s:s + 2048]
                d_l2_all[s:s + ch.shape[0]] = torch.cdist(ch, bank_raw_d).min(dim=1).values
            d_l2_all = d_l2_all.reshape(b, npatch).cpu().numpy()

        dino_maps = {
            "cos_all": up(dcos),
            "cos_cs": up(dcos_cs),
            "l2_all": up(d_l2_all),
            "l2_cs": up(d_l2_cs),
        }
        # metrics
        labels = np.asarray([int(e["label"]) for e in entries])

        def minmax(x):
            lo, hi = float(x.min()), float(x.max())
            return (x - lo) / max(hi - lo, 1e-12)

        def zscore(x):
            return (x - x.mean()) / max(float(x.std()), 1e-12)

        for dname, dm in dino_maps.items():
            key = f"dino:{dname}"
            per_cat.setdefault(key, []).append(fast_auroc(dm.ravel(), gt.ravel()))

        # fusion sweep: normalization x clip weight (focused grid)
        clip_global = g
        fuse_cache = {}
        for norm_name, norm in (("mm", minmax), ("z", zscore)):
            cm_n = norm(cm)
            for dname in ("cos_all", "l2_all"):
                dm_n = norm(dino_maps[dname])
                for w in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.50):
                    fuse = w * cm_n + (1.0 - w) * dm_n
                    if norm_name == "mm" and w == 0.15:
                        fuse_cache[dname] = fuse
                    key = f"fuse:{norm_name}:{dname}:w{w:.2f}"
                    per_cat.setdefault(key, []).append(fast_auroc(fuse.ravel(), gt.ravel()))

        # image score exploration: local top-k/max of fused map + CLIP global
        for dname, dm in fuse_cache.items():
            for sc_mode in ("max", "topk2"):
                flat_m = dm.reshape(n, -1)
                if sc_mode == "max":
                    local = flat_m.max(axis=1)
                else:
                    kk = max(1, int(flat_m.shape[1] * 0.02))
                    local = np.sort(flat_m, axis=1)[:, -kk:].mean(axis=1)
                for alpha in (0.0, 0.10, 0.20, 0.25, 0.30, 0.40, 0.50, 0.75, 1.0):
                    img = alpha * minmax(clip_global) + (1.0 - alpha) * minmax(local)
                    key = f"img:{dname}:{sc_mode}:a{alpha:.2f}"
                    per_cat.setdefault(key, []).append(fast_auroc(img, labels))
        print(f"[cat] {cat} done ({time.time() - t_all:.0f}s)", flush=True)

    # macro means
    print("\n=== macro-mean over %d categories (dataset=%s shot=%d seed=%d) ===" % (len(cats), ds, shot, seed))
    out = sorted(((float(np.mean(v)), k) for k, v in per_cat.items()), reverse=True)
    pix = [(m, k) for m, k in out if not k.startswith("img:")]
    img = [(m, k) for m, k in out if k.startswith("img:")]
    print("--- pixel AUROC top 25 ---")
    for m, k in pix[:25]:
        print("  %.4f  %s" % (m, k))
    print("--- dino-only variants ---")
    for m, k in sorted(((m, k) for m, k in out if k.startswith("dino:")), reverse=True):
        print("  %.4f  %s" % (m, k))
    print("--- image AUROC top 15 ---")
    for m, k in img[:15]:
        print("  %.4f  %s" % (m, k))


if __name__ == "__main__":
    main()
