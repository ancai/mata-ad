"""Offline audit of the test-set (transductive) min-max normalization in MATA.

The published MATA configuration normalizes maps and image scores with the
min/max of the whole category test batch (`_minmax` in `src/methods/ours.py`),
which is transductive: deployment would need the complete test batch before
scoring a single image. This script recomputes the same cached features with
non-transductive alternatives and quantifies the change in image and pixel
AUROC, using only the CLIP / DINOv2 test-token caches written by
`scripts/_tune_ours.py` plus the DINOv2 memory banks of the selected few-shot
training images (no full re-run of the pipeline).

Variants
--------
Pixel maps (w=0.15 fixed):
  T        current: min-max over the category test batch (transductive)
  P_mm     per-image min-max of both maps (no test-set statistics)
  P_z      per-image z-score of both maps
  P_mixC   per-image min-max CLIP map + batch min-max DINO map
  P_mixD   batch min-max CLIP map + per-image min-max DINO map
  *_c/*_d  single-branch references (CLIP / DINO only)
Image scores (alpha=0.40 fixed unless stated):
  cur      current: alpha*mm_batch(g) + (1-alpha)*mm_batch(local_T)
  bi_bmm   alpha*mm_batch(g) + (1-alpha)*mm_batch(local_P)
  fixed    alpha*sigmoid((g-c_g)/s_g) + (1-alpha)*local_P, with c_g, s_g fixed
           once on the calibration setting (MVTec AD, k=1, seed 42) and reused
           unchanged for all other shots, seeds and VisA
  loc_only max of the per-image min-max fused map (no test-set statistics)
  g_only   raw CLIP global score (AUROC invariant to normalization)

Usage
-----
  python scripts/_norm_audit.py [dataset ...] [--shots 0,1,2,4,8]
      [--seeds 42,0,1] [--cats cat ...] [--out norm_audit]

Requires the same environment as the other experiment scripts (torch, CUDA
recommended). Outputs results/tables/<out>.md and <out>.json.
"""
from __future__ import annotations

import argparse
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
W_MAP = 0.15
ALPHA = 0.40
ALPHAS = (0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0)
SIZE = 256


def fast_auroc(scores, labels) -> float:
    """Vectorized AUROC (same convention as the ablation script)."""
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


def torch_auroc(scores, labels) -> float:
    """AUROC on a 1-D torch tensor (ties broken by sort order, as fast_auroc)."""
    import torch

    s = scores.reshape(-1).float()
    y = labels.reshape(-1).float()
    order = torch.argsort(s)
    ys = y[order]
    neg = 1.0 - ys
    neg_before = torch.cumsum(neg, dim=0) - neg
    u = (neg_before * ys).sum()
    n_pos = ys.sum()
    n_neg = neg.sum()
    return float((u / (n_pos * n_neg)).item())


def _gt_masks(entries, data_root, size=SIZE):
    from PIL import Image

    gt = np.zeros((len(entries), size, size), dtype=np.uint8)
    for i, e in enumerate(entries):
        if e.get("mask"):
            with Image.open(data_root / e["mask"]) as im:
                gt[i] = (np.asarray(im.convert("L").resize((size, size), Image.NEAREST)) > 0).astype(np.uint8)
    return gt


def _mm_batch(x):
    import torch

    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo).clamp_min(1e-12)


def _mm_img(x):
    """Per-image min-max normalization of (N, H, W) maps."""
    n = x.shape[0]
    flat = x.reshape(n, -1)
    lo = flat.min(dim=1, keepdim=True).values
    hi = flat.max(dim=1, keepdim=True).values
    return ((flat - lo) / (hi - lo).clamp_min(1e-12)).reshape_as(x)


def _z_img(x):
    import torch

    n = x.shape[0]
    flat = x.reshape(n, -1)
    mu = flat.mean(dim=1, keepdim=True)
    sd = flat.std(dim=1, unbiased=False, keepdim=True).clamp_min(1e-12)
    return ((flat - mu) / sd).reshape_as(x)


def _mm_1d(x):
    x = np.asarray(x, dtype=np.float64)
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-12:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def _sigmoid_1d(x, center, scale):
    z = np.clip((np.asarray(x, dtype=np.float64) - center) / scale, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def _mean_std(vals):
    arr = np.asarray([v for v in vals if v is not None], dtype=np.float64)
    if arr.size == 0:
        return None
    if arr.size == 1:
        return {"mean": float(arr[0]), "std": 0.0, "n": 1}
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)), "n": int(arr.size)}


def fmt(stat):
    if stat is None:
        return "--"
    return f"{stat['mean']:.4f}±{stat['std']:.4f}" if stat["n"] > 1 else f"{stat['mean']:.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*", default=None,
                    help="datasets (default: mvtec-ad visa)")
    ap.add_argument("--shots", default="0,1,2,4,8")
    ap.add_argument("--seeds", default="42,0,1")
    ap.add_argument("--cats", nargs="*", default=None)
    ap.add_argument("--out", default="norm_audit")
    ap.add_argument("--device", default=os.environ.get("PAPER3_DEVICE", "cuda:0"))
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from PIL import Image
    from torchvision import transforms

    from src.methods import make_method

    datasets = args.datasets or ["mvtec-ad", "visa"]
    shots = [int(s) for s in args.shots.split(",") if s.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    assert 0 <= W_MAP <= 1 and 0 <= ALPHA <= 1

    CACHE.mkdir(parents=True, exist_ok=True)
    device = args.device if torch.cuda.is_available() or not args.device.startswith("cuda") else "cpu"
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print(f"[warn] cuda requested ({args.device}) but not available; falling back to cpu", flush=True)
        device = "cpu"

    train_cfg = common.load_train_cfg()
    method_cfg = common.load_methods()["ours"]
    img_size = int(train_cfg.get("image_size", 448))
    dino_size = max(14, (img_size // 14) * 14)

    method = make_method("ours", category="dummy", shot=max(seeds[0], 1), seed=seeds[0],
                         device=device, train_cfg=train_cfg, method_cfg=method_cfg)
    method._ensure_clip()
    dino_model, dev = method._ensure_dino()
    dino_model.eval()
    method.model = None

    tf_dino = transforms.Compose([
        transforms.Resize((dino_size, dino_size)),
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

    t_start = time.time()
    # payload[(ds, shot, seed, cat)] = compact per-category arrays for image scores
    payload = {}
    # metrics per (ds, shot, seed) -> list over categories (macro averaged later)
    per_cat_vals = {}
    meta = {"w_map": W_MAP, "alpha": ALPHA, "alphas": list(ALPHAS), "device": device,
            "cache": str(CACHE), "datasets": datasets, "shots": shots, "seeds": seeds,
            "cats_filter": args.cats, "size": SIZE}

    for ds in datasets:
        split = common.load_split(ds)
        data_root = common.dataset_root(ds)
        cats = [c for c in split["categories"].keys() if not args.cats or c in args.cats]
        print(f"[{ds}] {len(cats)} categories, data_root={data_root}", flush=True)

        for cat in cats:
            info = split["categories"][cat]
            entries = info["test"]
            n = len(entries)
            labels = np.asarray([int(e["label"]) for e in entries], dtype=np.int64)
            gt = _gt_masks(entries, data_root)
            gt_flat = torch.from_numpy(gt.reshape(-1)).to(dev)

            cpath = CACHE / f"{ds}_{cat}_clip.npz"
            dpath = CACHE / f"{ds}_{cat}_dino_test.npy"
            images = None
            if cpath.exists():
                z = np.load(cpath)
                g = z["g"].astype(np.float32)
                cm = z["cm"].astype(np.float32)
            else:
                images = [Image.open(data_root / e["file"]).convert("RGB") for e in entries]
                method.category = cat
                method._pos_proto = None
                method._neg_proto = None
                g = method._clip_global_scores(images).astype(np.float32)
                cm = method._clip_dense_maps(images, (SIZE, SIZE)).astype(np.float32)
                np.savez_compressed(cpath, g=g, cm=cm.astype(np.float16))
                print(f"[cache] wrote {cpath}", flush=True)
            if dpath.exists():
                dt_np = np.load(dpath).astype(np.float32)
            else:
                if images is None:
                    images = [Image.open(data_root / e["file"]).convert("RGB") for e in entries]
                dt_np = dino_raw(images).numpy().astype(np.float16)
                np.save(dpath, dt_np)
                dt_np = dt_np.astype(np.float32)
                print(f"[cache] wrote {dpath}", flush=True)
            b, npatch, c_dim = dt_np.shape
            side = int(round(npatch ** 0.5))
            assert side * side == npatch
            dt_n = F.normalize(torch.from_numpy(dt_np).reshape(-1, c_dim).to(dev), dim=-1)
            cm_t = torch.from_numpy(cm).to(dev)

            def loc_from_map(m):
                return m.reshape(m.shape[0], -1).max(dim=1).values.cpu().numpy().astype(np.float64)

            for shot in shots:
                seed_list = [seeds[0]] if shot == 0 else seeds
                for seed in seed_list:
                    t0 = time.time()
                    if shot > 0:
                        train_files = common.select_shots(info["train_normal"], shot, seed, category=cat)
                        train_imgs = [Image.open(data_root / rel).convert("RGB") for rel in train_files]
                        bank_raw = dino_raw(train_imgs).reshape(-1, c_dim)
                        if bank_raw.shape[0] > 20000:
                            gt_rng = torch.Generator().manual_seed(seed)
                            idx = torch.randperm(bank_raw.shape[0], generator=gt_rng)[:20000]
                            bank_raw = bank_raw[idx]
                        bank_n = F.normalize(bank_raw.to(dev), dim=-1)
                        max_sim = torch.empty(dt_n.shape[0], device=dev)
                        with torch.no_grad():
                            for s in range(0, dt_n.shape[0], 2048):
                                ch = dt_n[s:s + 2048]
                                max_sim[s:s + ch.shape[0]] = (ch @ bank_n.T).max(dim=1).values
                        dist = (1.0 - max_sim).reshape(b, 1, side, side)
                        dm_t = F.interpolate(dist, size=(SIZE, SIZE), mode="bilinear",
                                             align_corners=False)[:, 0]
                    else:
                        dm_t = None

                    pix = {}
                    with torch.no_grad():
                        if dm_t is None:
                            T = _mm_batch(cm_t)
                            pmm = _mm_img(cm_t)
                            pz = _z_img(cm_t)
                        else:
                            T = W_MAP * _mm_batch(cm_t) + (1.0 - W_MAP) * _mm_batch(dm_t)
                            pmm = W_MAP * _mm_img(cm_t) + (1.0 - W_MAP) * _mm_img(dm_t)
                            pz = W_MAP * _z_img(cm_t) + (1.0 - W_MAP) * _z_img(dm_t)
                        pix["pix_T"] = torch_auroc(T, gt_flat)
                        pix["pix_Pmm"] = torch_auroc(pmm, gt_flat)
                        pix["pix_Pz"] = torch_auroc(pz, gt_flat)
                        if dm_t is not None:
                            # component / mixed references
                            mix_c = W_MAP * _mm_img(cm_t) + (1.0 - W_MAP) * _mm_batch(dm_t)
                            mix_d = W_MAP * _mm_batch(cm_t) + (1.0 - W_MAP) * _mm_img(dm_t)
                            pix["pix_mixC"] = torch_auroc(mix_c, gt_flat)
                            pix["pix_mixD"] = torch_auroc(mix_d, gt_flat)
                            pix["pix_Tc"] = torch_auroc(_mm_batch(cm_t), gt_flat)
                            pix["pix_Pc"] = torch_auroc(_mm_img(cm_t), gt_flat)
                            pix["pix_Td"] = torch_auroc(_mm_batch(dm_t), gt_flat)
                            pix["pix_Pd"] = torch_auroc(_mm_img(dm_t), gt_flat)
                        locT = loc_from_map(T) if dm_t is not None else None
                        locP = loc_from_map(pmm) if dm_t is not None else None

                    payload[(ds, shot, seed, cat)] = {
                        "g": np.asarray(g, dtype=np.float64),
                        "labels": labels,
                        "locT": locT,
                        "locP": locP,
                    }
                    key = (ds, shot, seed)
                    per_cat_vals.setdefault(key, {}).setdefault(cat, {}).update(pix)
                    print(f"[{ds}] {cat} k={shot} s={seed}: "
                          f"pix T={pix['pix_T']:.4f} Pmm={pix['pix_Pmm']:.4f} "
                          f"Pz={pix['pix_Pz']:.4f} ({time.time() - t0:.1f}s)", flush=True)

            del dt_n
            if dev.startswith("cuda"):
                torch.cuda.empty_cache()
            print(f"[{ds}] {cat} done ({time.time() - t_start:.0f}s elapsed)", flush=True)

    # ---------------------------------------------------------------- image scores
    # Fixed calibration constants from the paper's calibration setting
    # (MVTec AD, k=1, seed 42, all categories, both diagnostic configurations).
    tune_ds, tune_shot, tune_seed = "mvtec-ad", 1, seeds[0]
    tune_keys = sorted(k for k in payload if k[:3] == (tune_ds, tune_shot, tune_seed))
    if not tune_keys and payload:
        # fall back to the first available key with k>=1
        first = next((k[:3] for k in payload if k[1] >= 1), None)
        if first is not None:
            tune_ds, tune_shot, tune_seed = first
            tune_keys = sorted(k for k in payload if k[:3] == first)
    fixed = None
    alpha_f = ALPHA
    if tune_keys:
        g_pool = np.concatenate([payload[k]["g"] for k in tune_keys])
        loc_pool = np.concatenate([payload[k]["locP"] for k in tune_keys])
        c_g = float(np.median(g_pool))
        q10, q90 = np.quantile(g_pool, [0.10, 0.90])
        s_g = float(max((q90 - q10) / 2.563103131, 1e-9))
        fixed = {"center": c_g, "scale": s_g, "calibrated_on": f"{tune_ds} k={tune_shot} seed={tune_seed}",
                 "g_median": c_g, "g_q10": float(q10), "g_q90": float(q90)}
        # select alpha for the fixed calibration on the same tuning setting
        best = (-1.0, ALPHA)
        for a in ALPHAS:
            vals = []
            for k in tune_keys:
                p = payload[k]
                s = a * _sigmoid_1d(p["g"], c_g, s_g) + (1.0 - a) * p["locP"]
                vals.append(fast_auroc(s, p["labels"]))
            m = float(np.mean(vals))
            if m > best[0] + 1e-12 or (abs(m - best[0]) <= 1e-12 and abs(a - ALPHA) < abs(best[1] - ALPHA)):
                best = (m, a)
        alpha_f = float(best[1])
        fixed["alpha_selected"] = alpha_f
        fixed["tuning_image_auroc_at_alpha"] = float(best[0])
        print(f"[fixed] center={c_g:.6f} scale={s_g:.6f} alpha_f={alpha_f:.2f} "
              f"(tuning image AUROC {best[0]:.4f})", flush=True)

    # Evaluate image score variants per category
    for (ds, shot, seed, cat), p in payload.items():
        if shot == 0:
            vals = {"img_g_only": fast_auroc(p["g"], p["labels"])}
        else:
            g, lab = p["g"], p["labels"]
            locT, locP = p["locT"], p["locP"]
            vals = {
                "img_cur": fast_auroc(ALPHA * _mm_1d(g) + (1.0 - ALPHA) * _mm_1d(locT), lab),
                "img_bi_bmm": fast_auroc(ALPHA * _mm_1d(g) + (1.0 - ALPHA) * _mm_1d(locP), lab),
                "img_locP_only": fast_auroc(locP, lab),
                "img_locT_only": fast_auroc(locT, lab),
                "img_g_only": fast_auroc(g, lab),
            }
            if fixed is not None:
                gn = _sigmoid_1d(g, fixed["center"], fixed["scale"])
                vals["img_fixed_040"] = fast_auroc(ALPHA * gn + (1.0 - ALPHA) * locP, lab)
                vals["img_fixed_af"] = fast_auroc(alpha_f * gn + (1.0 - alpha_f) * locP, lab)
        per_cat_vals[(ds, shot, seed)][cat].update(vals)

    # ------------------------------------------------------------- aggregation
    def agg_metric(ds, shot, seed_list, metric):
        vals = []
        for seed in seed_list:
            per_cat = per_cat_vals.get((ds, shot, seed), {})
            if not per_cat:
                vals.append(None)
                continue
            cvals = [per_cat[c].get(metric) for c in per_cat if per_cat[c].get(metric) is not None]
            vals.append(float(np.mean(cvals)) if cvals else None)
        return vals

    per_seed = {}
    summary = {}
    for ds in datasets:
        for shot in shots:
            seed_list = [seeds[0]] if shot == 0 else seeds
            metrics = sorted({m for s in seed_list for c in per_cat_vals.get((ds, shot, s), {}).values()
                              for m in c})
            per_seed[ds] = per_seed.get(ds, {})
            per_seed[ds][str(shot)] = {}
            summary[ds] = summary.get(ds, {})
            summary[ds][str(shot)] = {}
            for m in metrics:
                vals = agg_metric(ds, shot, seed_list, m)
                per_seed[ds][str(shot)][m] = {str(s): v for s, v in zip(seed_list, vals)}
                summary[ds][str(shot)][m] = _mean_std(vals)

    # reproduction check against the seed-42 k=1 MVTec ablation table
    repro = {}
    try:
        abl = common.read_json(common.TABLES_DIR / "ablation_ours.json")
        abl_r = abl.get("results", {}).get(str(seeds[0]), {})
        ref_pix = abl_r.get("pix:mm:w0.15")
        ref_img = abl_r.get("img:max:a0.40")
        got_pix = per_seed.get("mvtec-ad", {}).get("1", {}).get("pix_T", {}).get(str(seeds[0]))
        got_img = per_seed.get("mvtec-ad", {}).get("1", {}).get("img_cur", {}).get(str(seeds[0]))
        repro = {"reference_pixel_auroc": ref_pix, "audit_pixel_auroc": got_pix,
                 "reference_image_auroc": ref_img, "audit_image_auroc": got_img}
        if ref_pix is not None and got_pix is not None:
            repro["pixel_delta"] = got_pix - ref_pix
        if ref_img is not None and got_img is not None:
            repro["image_delta"] = got_img - ref_img
    except Exception as exc:  # pragma: no cover - reporting only
        repro = {"error": str(exc)}

    # --------------------------------------------------------------------- output
    out_md = common.TABLES_DIR / f"{args.out}.md"
    out_json = common.TABLES_DIR / f"{args.out}.json"
    out_json.write_text(json.dumps({
        "meta": meta, "fixed_calibration": fixed, "reproduction": repro,
        "per_seed": per_seed, "summary": summary,
    }, indent=1), encoding="utf-8")

    lines = []
    lines.append(f"# Non-transductive normalization audit ({', '.join(datasets)})")
    lines.append("")
    lines.append("Maps: `w=0.15`; image scores: `alpha=0.40` unless stated. Per-category macro "
                 "mean±sd over seeds; `k=0` is seed independent. `T` = current per-category "
                 "min–max over the whole test batch (transductive); `P_mm`/`P_z` = per-image "
                 "min–max / z-score of both maps; `P_mixC`/`P_mixD` normalize only the CLIP or "
                 "only the DINO map per image.")
    lines.append("")
    if fixed is not None:
        lines.append(f"Fixed image calibration: `g_n = sigmoid((g - {fixed['center']:.6f}) / "
                     f"{fixed['scale']:.6f})`, constants fitted once on {fixed['calibrated_on']}; "
                     f"selected alpha_f = {alpha_f:.2f} on the same setting. "
                     f"`loc_only` = max of the per-image min–max fused map.")
        lines.append("")

    lines.append("## Pixel AUROC")
    lines.append("")
    lines.append("| Dataset | k | T (current) | P_mm (per-image) | Δ P_mm | P_z (per-image) | Δ P_z |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for ds in datasets:
        for shot in shots:
            s = summary[ds][str(shot)]
            t = s.get("pix_T", {}).get("mean")
            pm = s.get("pix_Pmm", {}).get("mean")
            pz = s.get("pix_Pz", {}).get("mean")
            dm = (pm - t) if (pm is not None and t is not None) else None
            dz = (pz - t) if (pz is not None and t is not None) else None
            lines.append(f"| {ds} | {shot} | {fmt(s.get('pix_T'))} | {fmt(s.get('pix_Pmm'))} | "
                         f"{'' if dm is None else f'{dm:+.4f}'} | {fmt(s.get('pix_Pz'))} | "
                         f"{'' if dz is None else f'{dz:+.4f}'} |")
    lines.append("")
    lines.append("### Pixel AUROC — single branches and mixed normalization (seed "
                 f"{seeds[0]})")
    lines.append("")
    lines.append("| Dataset | k | CLIP batch (Tc) | CLIP per-image (Pc) | DINO batch (Td) | "
                 "DINO per-image (Pd) | P_mixC | P_mixD |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for ds in datasets:
        for shot in shots:
            v = per_seed.get(ds, {}).get(str(shot), {})
            def gv(m):
                x = v.get(m, {}).get(str(seeds[0]))
                return "--" if x is None else f"{x:.4f}"
            if v.get("pix_Pc", {}).get(str(seeds[0])) is None and v.get("pix_Td", {}).get(str(seeds[0])) is None:
                continue
            lines.append(f"| {ds} | {shot} | {gv('pix_Tc')} | {gv('pix_Pc')} | {gv('pix_Td')} | "
                         f"{gv('pix_Pd')} | {gv('pix_mixC')} | {gv('pix_mixD')} |")
    lines.append("")
    lines.append("## Image AUROC")
    lines.append("")
    lines.append("| Dataset | k | T (current) | per-image maps + batch-mm scores (α=.40) | "
                 "fixed cal α=.40 | fixed cal α_f | Δ fixed α_f vs T | local only (per-image) | "
                 "g only |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for ds in datasets:
        for shot in shots:
            if shot == 0:
                continue
            s = summary[ds][str(shot)]
            t = s.get("img_cur", {}).get("mean")
            fa = s.get("img_fixed_af", {}).get("mean")
            d = (fa - t) if (fa is not None and t is not None) else None
            lines.append(f"| {ds} | {shot} | {fmt(s.get('img_cur'))} | {fmt(s.get('img_bi_bmm'))} | "
                         f"{fmt(s.get('img_fixed_040'))} | {fmt(s.get('img_fixed_af'))} | "
                         f"{'' if d is None else f'{d:+.4f}'} | {fmt(s.get('img_locP_only'))} | "
                         f"{fmt(s.get('img_g_only'))} |")
    lines.append("")
    lines.append("Notes: image AUROC of `g_only` is invariant to any monotone normalization; the "
                 "transductive effect on image AUROC enters only through the linear mixture of "
                 "the global and local score. `k=0` returns the raw global score, so its image "
                 "AUROC equals `g_only`.")
    lines.append("")
    if repro:
        lines.append("## Reproduction check (MVTec AD, k=1, seed "
                     f"{seeds[0]})")
        lines.append("")
        lines.append(f"- pixel AUROC: audit {repro.get('audit_pixel_auroc')} vs ablation "
                     f"{repro.get('reference_pixel_auroc')} (Δ {repro.get('pixel_delta')})")
        lines.append(f"- image AUROC: audit {repro.get('audit_image_auroc')} vs ablation "
                     f"{repro.get('reference_image_auroc')} (Δ {repro.get('image_delta')})")
        lines.append("")

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    print(f"[saved] {out_md} , {out_json}  (total {time.time() - t_start:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
