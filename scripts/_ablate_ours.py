"""Ablation / sensitivity sweep for `ours` (text-only / structure-only / fusion,
normalization, fusion weight, image score mode and alpha).

Reuses the CLIP / DINOv2 test-token caches written by `scripts/_tune_ours.py`
(`PAPER3_EXP_CACHE`, default /root/autodl-tmp/exp_cache) and recomputes the
DINOv2 memory-bank maps for the selected shot(s)/seed(s).

Usage:
  python scripts/_ablate_ours.py [dataset] [shot] [seed ...]
Outputs:
  results/tables/ablation_ours.md + ablation_ours.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import common  # noqa: E402

CACHE = Path(os.environ.get("PAPER3_EXP_CACHE", "/root/autodl-tmp/exp_cache"))
W_GRID = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.75, 1.0)
ALPHAS = (0.0, 0.10, 0.20, 0.25, 0.30, 0.40, 0.50, 0.75, 1.0)


def fast_auroc(scores, labels) -> float:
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


def minmax(x):
    lo, hi = float(x.min()), float(x.max())
    return (x - lo) / max(hi - lo, 1e-12)


def zscore(x):
    return (x - x.mean()) / max(float(x.std()), 1e-12)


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
    seeds = [int(s) for s in sys.argv[3:]] or [42]
    CACHE.mkdir(parents=True, exist_ok=True)

    split = common.load_split(ds)
    data_root = common.dataset_root(ds)
    cats = list(split["categories"].keys())

    from src.methods import make_method

    method = make_method("ours", category=cats[0], shot=shot, seed=seeds[0], device="cuda:0",
                         train_cfg=common.load_train_cfg(), method_cfg=common.load_methods()["ours"])
    method._ensure_clip()
    dino_model, dev = method._ensure_dino()
    dino_model.eval()
    method.model = None

    tf_dino = transforms.Compose([
        transforms.Resize((448, 448)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    def dino_raw(images, batch=8):
        outs = []
        with torch.no_grad():
            for i in range(0, len(images), batch):
                x = torch.stack([tf_dino(im) for im in images[i:i + batch]]).to(dev)
                o = dino_model.forward_features(x)
                t = o.get("x_norm_patchtokens") if isinstance(o, dict) else o
                outs.append(t.float().cpu())
        return torch.cat(outs, 0)

    t_all = time.time()
    # per seed: key -> list of per-category AUROC
    acc = {}

    for cat in cats:
        info = split["categories"][cat]
        entries = info["test"]
        n = len(entries)
        gt = _gt_masks(entries, data_root)
        labels = np.asarray([int(e["label"]) for e in entries])
        images = [Image.open(data_root / e["file"]).convert("RGB") for e in entries]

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
        dpath = CACHE / f"{ds}_{cat}_dino_test.npy"
        if dpath.exists():
            dt_raw = torch.from_numpy(np.load(dpath).astype(np.float32))
        else:
            dt_raw = dino_raw(images)
            np.save(dpath, dt_raw.numpy().astype(np.float16))
        b, npatch, c = dt_raw.shape
        side = int(round(npatch ** 0.5))

        def up(dist_t):
            t = torch.as_tensor(dist_t).float()
            return F.interpolate(t.reshape(b, 1, side, side), size=(256, 256),
                                 mode="bilinear", align_corners=False)[:, 0].numpy()

        flat = dt_raw.reshape(-1, c).to(dev)
        dt_n = F.normalize(flat, dim=-1)

        for seed in seeds:
            gtorch = torch.Generator().manual_seed(seed)
            train_files = common.select_shots(info["train_normal"], shot, seed, category=cat)
            train_imgs = [Image.open(data_root / rel).convert("RGB") for rel in train_files]
            bank_raw = dino_raw(train_imgs).reshape(-1, c)
            if bank_raw.shape[0] > 20000:
                idx = torch.randperm(bank_raw.shape[0], generator=gtorch)[:20000]
                bank_raw = bank_raw[idx]
            flat_b = bank_raw.to(dev)
            bank_n = F.normalize(flat_b, dim=-1)
            max_sim = torch.empty(dt_n.shape[0], device=dev)
            with torch.no_grad():
                for s in range(0, dt_n.shape[0], 2048):
                    ch = dt_n[s:s + 2048]
                    max_sim[s:s + ch.shape[0]] = (ch @ bank_n.T).max(dim=1).values
            dm = up((1.0 - max_sim).reshape(b, npatch).cpu().numpy())

            seed_acc = acc.setdefault(seed, {})

            def add(key, val):
                seed_acc.setdefault(key, []).append(float(val))

            for norm_name, norm in (("mm", minmax), ("z", zscore)):
                cm_n = norm(cm)
                dm_n = norm(dm)
                for w in W_GRID:
                    fuse = w * cm_n + (1.0 - w) * dm_n
                    add(f"pix:{norm_name}:w{w:.2f}", fast_auroc(fuse.ravel(), gt.ravel()))

            # image-level using the tuned config: mm, w=0.15
            fuse = 0.15 * minmax(cm) + 0.85 * minmax(dm)
            flat_m = fuse.reshape(n, -1)
            locals_ = {
                "max": flat_m.max(axis=1),
                "topk2": np.sort(flat_m, axis=1)[:, -max(1, int(flat_m.shape[1] * 0.02)):].mean(axis=1),
            }
            # image-level AUROC is computed after the loop (needs per-category
            # label vectors); store the local/global score vectors here.
            if "_img_scores" not in seed_acc:
                seed_acc["_img_scores"] = []
            seed_acc["_img_scores"].append((cat, {m: np.asarray(v) for m, v in locals_.items()}, np.asarray(g)))

        print(f"[cat] {cat} done ({time.time() - t_all:.0f}s)", flush=True)

    # image AUROC per (mode, alpha): accumulate across categories for each seed
    # re-walk stored per-cat image score payloads (per seed they were appended in
    # the same order; grouped by len(cats) chunks)
    results = {}
    for seed in seeds:
        seed_acc = acc[seed]
        payload = seed_acc.pop("_img_scores")
        # need labels/gt per category again -> reload quickly from split
        labels_by_cat = {}
        for cat in cats:
            entries = split["categories"][cat]["test"]
            labels_by_cat[cat] = np.asarray([int(e["label"]) for e in entries])
        for i, cat in enumerate(cats):
            c_cat, loc, gsc = payload[i]
            for sc_mode, local in loc.items():
                for a in ALPHAS:
                    img = a * minmax(gsc) + (1.0 - a) * minmax(local)
                    seed_acc.setdefault(f"img:{sc_mode}:a{a:.2f}", []).append(
                        float(fast_auroc(img, labels_by_cat[cat])))
        results[seed] = {k: float(np.mean(v)) for k, v in seed_acc.items()}

    def avg(key):
        return float(np.mean([results[s][key] for s in seeds]))

    md = []
    md.append(f"# `ours` ablation / sensitivity ({ds}, shot={shot}, seeds={seeds})")
    md.append("")
    md.append("Macro mean over categories" + (f", mean over seeds {seeds}" if len(seeds) > 1 else "") + ".")
    md.append("")
    md.append("## Branches & fusion weight (pixel AUROC)")
    md.append("")
    md.append("| normalization | CLIP dense weight w | pixel AUROC |")
    md.append("|---|---:|---:|")
    for norm_name in ("mm", "z"):
        for w in W_GRID:
            tag = " (CLIP dense only)" if w == 1.0 else (" (DINO only)" if w == 0.0 else "")
            md.append(f"| {norm_name} | {w:.2f}{tag} | {avg(f'pix:{norm_name}:w{w:.2f}'):.4f} |")
    md.append("")
    md.append("## Image score mode & alpha (mm, w=0.15)")
    md.append("")
    md.append("| local score | alpha (CLIP global weight) | image AUROC |")
    md.append("|---|---:|---:|")
    for sc_mode in ("max", "topk2"):
        for a in ALPHAS:
            md.append(f"| {sc_mode} | {a:.2f} | {avg(f'img:{sc_mode}:a{a:.2f}'):.4f} |")
    md.append("")
    md.append("Notes: baseline config used in the paper = `mm`, w=0.15, local `max`, alpha=0.40 "
              "(pixel: `mm:w0.15`; image: `max:a0.40`).")

    out_md = common.TABLES_DIR / "ablation_ours.md"
    out_json = common.TABLES_DIR / "ablation_ours.json"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    out_json.write_text(json.dumps({"dataset": ds, "shot": shot, "seeds": seeds, "results": results},
                                   indent=1), encoding="utf-8")
    print("\n".join(md))
    print(f"[saved] {out_md} , {out_json}")


if __name__ == "__main__":
    main()
