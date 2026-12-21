"""Audit follow-up: can a fully non-transductive image score recover the
transductive image AUROC of MATA?

`scripts/_norm_audit.py` showed that the published image score
`alpha*mm_batch(g) + (1-alpha)*mm_batch(max fused map)` loses 0.06-0.14
image AUROC once the per-category test-batch min-max is removed.  The
per-image min-max variant in that audit destroys the information carried
by the *magnitude* of the map peaks, because every image is rescaled to
[0, 1] on its own.

This script therefore tests a different, still strictly non-transductive
image score:

  * anomaly maps are used at their RAW distance scale (no test-batch
    statistics at all):  C = CLIP dense map, D = DINOv2 1 - max cosine,
    fused = w*C + (1-w)*D with w = 0.15 (same weight as the paper);
  * the local image score is computed directly from that raw map
    (max or top-2% mean, plus the single-branch references);
  * every scalar score (global CLIP score g and the local score L) is
    mapped through a fixed sigmoid sigmoid((x - c) / s) whose constants
    (c, s) are fitted ONCE on the calibration setting (MVTec AD, k=1,
    seed 42, all categories; c = median, s = (q90-q10)/2.563, i.e. the
    same protocol as the fixed calibration of `_norm_audit.py`), and are
    then reused unchanged for every other shot, seed and dataset;
  * the fusion weight alpha is selected once on the same calibration
    setting from the grid in `_norm_audit.ALPHAS`.

Only cached test features in `exp_cache` are read (`*_clip.npz` and
`*_dino_test.npy`); the small DINOv2 memory banks are rebuilt exactly as
in `_norm_audit.py`.  No test-batch statistics are ever computed.

Usage:
  python scripts/_norm_raw_img.py [dataset ...] [--shots 1,2,4,8]
      [--seeds 42,0,1] [--cats cat ...] [--out norm_raw_img]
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
from _norm_audit import (  # noqa: E402
    ALPHA,
    ALPHAS,
    CACHE,
    SIZE,
    W_MAP,
    _mean_std,
    _mm_batch,
    _sigmoid_1d,
    fast_auroc,
)

CAL_DIV = 2.563103131  # (q90-q10)/sigma for a Gaussian


def _topk_mean(flat, frac: float = 0.02):
    import torch

    k = max(1, int(flat.shape[1] * frac))
    return torch.topk(flat, k, dim=1).values.mean(dim=1)


def _fit_fixed(vals):
    pool = np.asarray(vals, dtype=np.float64)
    c = float(np.median(pool))
    q10, q90 = np.quantile(pool, [0.10, 0.90])
    s = float(max((q90 - q10) / CAL_DIV, 1e-9))
    return c, s, float(q10), float(q90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*", default=None,
                    help="datasets (default: mvtec-ad visa)")
    ap.add_argument("--shots", default="1,2,4,8")
    ap.add_argument("--seeds", default="42,0,1")
    ap.add_argument("--cats", nargs="*", default=None)
    ap.add_argument("--out", default="norm_raw_img")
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
    assert all(s > 0 for s in shots), "this audit only covers few-shot (k>=1)"

    device = args.device if torch.cuda.is_available() or not args.device.startswith("cuda") else "cpu"
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print(f"[warn] cuda requested ({args.device}) but not available; falling back to cpu", flush=True)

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
    payload = {}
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
            labels = np.asarray([int(e["label"]) for e in entries], dtype=np.int64)

            cpath = CACHE / f"{ds}_{cat}_clip.npz"
            dpath = CACHE / f"{ds}_{cat}_dino_test.npy"
            if not cpath.exists() or not dpath.exists():
                raise FileNotFoundError(
                    f"missing cache for {ds}/{cat}: {cpath.exists()=} {dpath.exists()=}; "
                    "run scripts/_norm_audit.py once to create the caches")
            z = np.load(cpath)
            g = z["g"].astype(np.float64)
            cm = z["cm"].astype(np.float32)
            dt_np = np.load(dpath).astype(np.float32)
            b, npatch, c_dim = dt_np.shape
            side = int(round(npatch ** 0.5))
            assert side * side == npatch
            dt_n = F.normalize(torch.from_numpy(dt_np).reshape(-1, c_dim).to(dev), dim=-1)
            cm_t = torch.from_numpy(cm).to(dev)
            cm_flat = cm_t.reshape(b, -1)

            for shot in shots:
                for seed in seeds:
                    t0 = time.time()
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
                        dm_raw = F.interpolate(dist, size=(SIZE, SIZE), mode="bilinear",
                                               align_corners=False)[:, 0]
                        # RAW maps: no min-max, no batch statistics
                        fused = W_MAP * cm_t + (1.0 - W_MAP) * dm_raw
                        ff = fused.reshape(b, -1)
                        dm_flat = dm_raw.reshape(b, -1)
                        loc_t = {
                            "fused_max": ff.max(dim=1).values,
                            "fused_top2": _topk_mean(ff),
                            "dino_max": dm_flat.max(dim=1).values,
                            "dino_top2": _topk_mean(dm_flat),
                            "clip_max": cm_flat.max(dim=1).values,
                            "clip_top2": _topk_mean(cm_flat),
                        }
                        loc = {k: v.double().cpu().numpy() for k, v in loc_t.items()}

                        # reference: current transductive image score
                        T_map = W_MAP * _mm_batch(cm_t) + (1.0 - W_MAP) * _mm_batch(dm_raw)
                        locT = T_map.reshape(b, -1).max(dim=1).values.double().cpu().numpy()
                    img_cur = fast_auroc(ALPHA * _mm_batch_1d(g) + (1.0 - ALPHA) * _mm_batch_1d(locT), labels)

                    payload[(ds, shot, seed, cat)] = {"g": g, "labels": labels, "loc": loc}
                    vals = {"img_cur": img_cur, "img_g_only": fast_auroc(g, labels)}
                    per_cat_vals.setdefault((ds, shot, seed), {}).setdefault(cat, {}).update(vals)
                    print(f"[{ds}] {cat} k={shot} s={seed}: cur={img_cur:.4f} "
                          f"raw fused_max={fast_auroc(loc['fused_max'], labels):.4f} "
                          f"raw fused_top2={fast_auroc(loc['fused_top2'], labels):.4f} "
                          f"({time.time() - t0:.1f}s)", flush=True)

            del dt_n
            if dev.startswith("cuda"):
                torch.cuda.empty_cache()
            print(f"[{ds}] {cat} done ({time.time() - t_start:.0f}s elapsed)", flush=True)

    # ---------------------------------------------- fixed calibration (label-free)
    tune_ds, tune_shot, tune_seed = "mvtec-ad", 1, seeds[0]
    tune_keys = sorted(k for k in payload if k[:3] == (tune_ds, tune_shot, tune_seed))
    if not tune_keys:
        first = next((k[:3] for k in payload), None)
        if first is not None:
            tune_ds, tune_shot, tune_seed = first
            tune_keys = sorted(k for k in payload if k[:3] == first)
    if not tune_keys:
        raise RuntimeError("no data to calibrate on")

    g_pool = np.concatenate([payload[k]["g"] for k in tune_keys])
    c_g, s_g, gq10, gq90 = _fit_fixed(g_pool)
    fixed = {"g": {"center": c_g, "scale": s_g, "q10": gq10, "q90": gq90},
             "candidates": {},
             "calibrated_on": f"{tune_ds} k={tune_shot} seed={tune_seed}"}

    cands = sorted(payload[tune_keys[0]]["loc"].keys())
    for name in cands:
        pool = np.concatenate([payload[k]["loc"][name] for k in tune_keys])
        c_l, s_l, lq10, lq90 = _fit_fixed(pool)
        best = (-1.0, ALPHA)
        for a in ALPHAS:
            vals = []
            for k in tune_keys:
                p = payload[k]
                s_img = (a * _sigmoid_1d(p["g"], c_g, s_g)
                         + (1.0 - a) * _sigmoid_1d(p["loc"][name], c_l, s_l))
                vals.append(fast_auroc(s_img, p["labels"]))
            m = float(np.mean(vals))
            if m > best[0] + 1e-12 or (abs(m - best[0]) <= 1e-12 and abs(a - ALPHA) < abs(best[1] - ALPHA)):
                best = (m, a)
        fixed["candidates"][name] = {
            "center": c_l, "scale": s_l, "q10": lq10, "q90": lq90,
            "alpha_selected": float(best[1]), "tuning_image_auroc": float(best[0]),
        }
        print(f"[fixed] {name}: center={c_l:.6f} scale={s_l:.6f} alpha_f={best[1]:.2f} "
              f"(tuning image AUROC {best[0]:.4f})", flush=True)
    print(f"[fixed] g: center={c_g:.6f} scale={s_g:.6f}", flush=True)

    # ------------------------------------------------------------ evaluation
    for (ds, shot, seed, cat), p in payload.items():
        g, lab = p["g"], p["labels"]
        gn = _sigmoid_1d(g, c_g, s_g)
        vals = per_cat_vals[(ds, shot, seed)][cat]
        for name in cands:
            L = p["loc"][name]
            fc = fixed["candidates"][name]
            ln = _sigmoid_1d(L, fc["center"], fc["scale"])
            af = fc["alpha_selected"]
            vals[f"raw_{name}_local"] = fast_auroc(L, lab)
            vals[f"raw_{name}_fixed_af"] = fast_auroc(af * gn + (1.0 - af) * ln, lab)
            vals[f"raw_{name}_fixed_040"] = fast_auroc(ALPHA * gn + (1.0 - ALPHA) * ln, lab)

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
        per_seed[ds] = {}
        summary[ds] = {}
        for shot in shots:
            seed_list = seeds
            metrics = sorted({m for s in seed_list for c in per_cat_vals.get((ds, shot, s), {}).values()
                              for m in c})
            per_seed[ds][str(shot)] = {}
            summary[ds][str(shot)] = {}
            for m in metrics:
                vals = agg_metric(ds, shot, seed_list, m)
                per_seed[ds][str(shot)][m] = {str(s): v for s, v in zip(seed_list, vals)}
                summary[ds][str(shot)][m] = _mean_std(vals)

    # PatchCore reference from the main summary table (if present)
    pc = {}
    try:
        main_sum = common.read_json(common.TABLES_DIR / "summary.json")["summary"]
        for ds in datasets:
            for shot in shots:
                pc[(ds, shot)] = main_sum[ds][str(shot)]["patchcore"]["image_auroc"]["mean"]
    except Exception as exc:  # pragma: no cover
        print(f"[warn] no PatchCore reference: {exc}", flush=True)

    # reproduction check: current transductive image AUROC at MVTec k=1 seed 42
    repro = {}
    try:
        abl = common.read_json(common.TABLES_DIR / "ablation_ours.json")
        ref_img = abl.get("results", {}).get(str(seeds[0]), {}).get("img:max:a0.40")
        got = per_seed.get("mvtec-ad", {}).get("1", {}).get("img_cur", {}).get(str(seeds[0]))
        repro = {"reference_image_auroc": ref_img, "audit_image_auroc": got}
        if ref_img is not None and got is not None:
            repro["delta"] = got - ref_img
    except Exception as exc:  # pragma: no cover
        repro = {"error": str(exc)}

    # ------------------------------------------------------------------ output
    out_md = common.TABLES_DIR / f"{args.out}.md"
    out_json = common.TABLES_DIR / f"{args.out}.json"
    out_json.write_text(json.dumps({
        "meta": meta, "fixed_calibration": fixed, "reproduction": repro,
        "patchcore_image_auroc": {f"{ds}|{k}": v for (ds, k), v in pc.items()},
        "per_seed": per_seed, "summary": summary,
    }, indent=1), encoding="utf-8")

    lines = []
    lines.append(f"# Non-transductive image scoring from raw distance maps ({', '.join(datasets)})")
    lines.append("")
    lines.append("Maps are used at their raw distance scale: `C` = CLIP dense map, "
                 "`D` = DINOv2 `1 - max cos`, `fused = 0.15*C + 0.85*D`; no test-batch "
                 "statistics enter the maps or the scores. Each scalar score `x` is mapped "
                 "by a fixed sigmoid `sigmoid((x - c)/s)` with `c = median`, "
                 "`s = (q90 - q10)/2.563` fitted once on the calibration setting "
                 f"(`{fixed['calibrated_on']}`) and reused unchanged; alpha is selected on "
                 "the same setting.")
    lines.append("")
    lines.append("| scalar | c | s | alpha_f | tuning image AUROC |")
    lines.append("|---|---:|---:|---:|---:|")
    lines.append(f"| g (CLIP global) | {c_g:.6f} | {s_g:.6f} | - | - |")
    for name in cands:
        fc = fixed["candidates"][name]
        lines.append(f"| {name} | {fc['center']:.6f} | {fc['scale']:.6f} | "
                     f"{fc['alpha_selected']:.2f} | {fc['tuning_image_auroc']:.4f} |")
    lines.append("")

    lines.append("## Image AUROC (macro over categories, mean over seeds)")
    lines.append("")
    header = "| Dataset | k | T (current) | PatchCore |"
    for name in cands:
        header += f" {name} | Δ vs T | Δ vs PC |"
    lines.append(header)
    sep = "|---|---:|---:|---:|"
    for _ in cands:
        sep += "---:|---:|---:|"
    lines.append(sep)
    for ds in datasets:
        for shot in shots:
            s = summary[ds][str(shot)]
            t = s.get("img_cur", {}).get("mean")
            p = pc.get((ds, shot))
            row = f"| {ds} | {shot} | " + (f"{t:.4f}" if t is not None else "--") + " | "
            row += f"{p:.4f} |" if p is not None else "-- |"
            for name in cands:
                v = s.get(f"raw_{name}_fixed_af", {}).get("mean")
                dv_t = (v - t) if (v is not None and t is not None) else None
                dv_p = (v - p) if (v is not None and p is not None) else None
                row += (" " + (f"{v:.4f}" if v is not None else "--")
                        + " | " + (f"{dv_t:+.4f}" if dv_t is not None else "--")
                        + " | " + (f"{dv_p:+.4f}" if dv_p is not None else "--") + " |")
            lines.append(row)
    lines.append("")

    lines.append("## Local score only (alpha = 0, raw map statistic; AUROC is label ranking only)")
    lines.append("")
    header = "| Dataset | k |"
    for name in cands:
        header += f" {name} |"
    lines.append(header)
    lines.append("|---|---:|" + "---:|" * len(cands))
    for ds in datasets:
        for shot in shots:
            s = summary[ds][str(shot)]
            row = f"| {ds} | {shot} |"
            for name in cands:
                v = s.get(f"raw_{name}_local", {}).get("mean")
                row += (f" {v:.4f} |" if v is not None else " -- |")
            lines.append(row)
    lines.append("")

    if pc:
        lines.append("## Mean over k = 1..8")
        lines.append("")
        lines.append("| Dataset | T | PatchCore |" + "".join(f" {n} | Δ vs T | Δ vs PC |" for n in cands))
        lines.append("|---|---:|---:|" + "---:|---:|---:|" * len(cands))
        for ds in datasets:
            def mm(metric):
                vals = [summary[ds][str(k)][metric]["mean"] for k in shots
                        if metric in summary[ds][str(k)] and summary[ds][str(k)][metric] is not None]
                return float(np.mean(vals)) if vals else None

            mt = mm("img_cur")
            mp = float(np.mean([pc[(ds, k)] for k in shots if (ds, k) in pc])) if any((ds, k) in pc for k in shots) else None
            row = f"| {ds} | {mt:.4f}" if mt is not None else f"| {ds} | --"
            row += f"| {mp:.4f} |" if mp is not None else "| -- |"
            for name in cands:
                v = mm(f"raw_{name}_fixed_af")
                row += (" " + (f"{v:.4f}" if v is not None else "--")
                        + " | " + (f"{v - mt:+.4f}" if (v is not None and mt is not None) else "--")
                        + " | " + (f"{v - mp:+.4f}" if (v is not None and mp is not None) else "--") + " |")
            lines.append(row)
        lines.append("")

    lines.append(f"Reproduction check (MVTec AD, k=1, seed {seeds[0]}): "
                 f"current image AUROC audit {repro.get('audit_image_auroc')} vs ablation "
                 f"{repro.get('reference_image_auroc')} (Δ {repro.get('delta')})")
    lines.append("")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    print(f"[saved] {out_md} , {out_json}  (total {time.time() - t_start:.0f}s)", flush=True)


def _mm_batch_1d(x):
    x = np.asarray(x, dtype=np.float64)
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-12:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


if __name__ == "__main__":
    main()
