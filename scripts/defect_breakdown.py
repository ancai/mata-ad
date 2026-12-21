"""Defect-type / defect-size breakdown of the saved `ours` vs PatchCore results.

Offline only: uses the per-run scores saved by `scripts/run.py` under
`results/runs/<run_id>/scores/<category>.npz` and the frozen masks in
`splits/<dataset>.json`. No model inference / GPU is needed.

Groups:
  * size buckets by mask area fraction: small (<1%), medium (1-5%), large (>5%);
    a bucket's AUROC uses the defect images in that bucket as positives and all
    normal images of the same category as negatives (macro mean over categories
    that contain at least one defect image in the bucket, then mean over seeds).
  * MVTec texture vs object categories (texture = carpet, grid, leather, tile, wood).

Usage:
  python scripts/defect_breakdown.py [datasets...] [--shots 1 2 4 8] [--methods ours patchcore]
Outputs:
  results/tables/defect_breakdown.md (+ .csv, .json)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402

MVTEC_TEXTURE = {"carpet", "grid", "leather", "tile", "wood"}
SIZE_BUCKETS = (("small (<1%)", 0.0, 0.01), ("medium (1-5%)", 0.01, 0.05), ("large (>5%)", 0.05, 1.01))
SEEDS = (42, 0, 1)


def fast_auroc(scores, labels) -> float:
    s = np.asarray(scores, dtype=np.float32).ravel()
    y = np.asarray(labels).ravel().astype(np.int8)
    if y.sum() == 0 or y.sum() == y.size:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ys = y[order]
    neg = 1 - ys
    neg_before = np.cumsum(neg) - neg
    u = float(neg_before[ys == 1].sum(dtype=np.float64))
    n_pos = int(ys.sum())
    n_neg = int(s.size - n_pos)
    return u / (n_pos * n_neg)


def load_mask(path: Path, size=(256, 256)) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as im:
        m = im.convert("L").resize(size, Image.NEAREST)
        return (np.asarray(m) > 0).astype(np.uint8)


def size_bucket(frac: float) -> str:
    for name, lo, hi in SIZE_BUCKETS:
        if lo <= frac < hi:
            return name
    return SIZE_BUCKETS[-1][0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*", default=["mvtec-ad", "visa"])
    ap.add_argument("--shots", nargs="+", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--methods", nargs="+", default=["ours", "patchcore"])
    ap.add_argument("--reuse-pixel", default=None,
                    help="previous defect_breakdown.json whose pixel_auroc values are reused "
                         "(maps unchanged); only image AUROC is recomputed, which is fast")
    args = ap.parse_args()

    reuse_pixel: dict[tuple, float] = {}
    if args.reuse_pixel:
        for r in json.loads(Path(args.reuse_pixel).read_text(encoding="utf-8")):
            reuse_pixel[(r["dataset"], r["method"], int(r["shot"]), r["group"])] = float(r["pixel_auroc"])
        print(f"[reuse] {len(reuse_pixel)} pixel AUROC values from {args.reuse_pixel}", flush=True)

    rows: list[dict] = []
    meta_counts: dict = {}

    for ds in args.datasets:
        split = common.load_split(ds)
        data_root = common.dataset_root(ds)
        cats = list(split["categories"].keys())
        # pre-compute per-entry metadata per category
        info_cache = {}
        for cat in cats:
            entries = split["categories"][cat]["test"]
            labels = np.asarray([int(e["label"]) for e in entries])
            fracs = np.full(len(entries), np.nan, dtype=np.float32)
            for i, e in enumerate(entries):
                if e.get("mask"):
                    m = load_mask(data_root / e["mask"])
                    fracs[i] = float(m.mean())
            buckets = [size_bucket(float(f)) if labels[i] == 1 else None for i, f in enumerate(fracs)]
            cat_group = ("texture" if cat in MVTEC_TEXTURE else "object") if ds == "mvtec-ad" else None
            info_cache[cat] = {"labels": labels, "buckets": buckets, "cat_group": cat_group,
                               "masks": [e.get("mask") or "" for e in entries]}

        # group definitions per category: name -> boolean mask of positive (defect) indices
        def groups_for(cat):
            ic = info_cache[cat]
            labels = ic["labels"]
            g = {}
            for name, _, _ in SIZE_BUCKETS:
                g[f"size:{name}"] = np.asarray([labels[i] == 1 and ic["buckets"][i] == name
                                                for i in range(len(labels))])
            if ic["cat_group"]:
                g[f"category:{ic['cat_group']}"] = labels == 1
            return g

        for method in args.methods:
            for shot in args.shots:
                per_seed_acc: dict[str, list[dict]] = {}
                for seed in SEEDS:
                    rid = f"{ds}__{method}__k{shot}__s{seed:03d}"
                    run_dir = common.RUNS_DIR / rid / "scores"
                    if not run_dir.is_dir():
                        continue
                    for cat in cats:
                        npz_path = run_dir / f"{cat}.npz"
                        if not npz_path.exists():
                            continue
                        z = np.load(npz_path, allow_pickle=False)
                        maps = z["anomaly_maps"].astype(np.float32)
                        img = z["image_scores"].astype(np.float32)
                        labels = info_cache[cat]["labels"]
                        n = len(labels)
                        if maps.shape[0] != n or img.shape[0] != n:
                            continue
                        gt = None
                        if not reuse_pixel:
                            gt = np.zeros(maps.shape, dtype=np.uint8)
                            for i, mrel in enumerate(info_cache[cat]["masks"]):
                                if mrel:
                                    gt[i] = load_mask(data_root / mrel)
                        norm_idx = np.where(labels == 0)[0]
                        for gname, pos_bool in groups_for(cat).items():
                            pos_idx = np.where(pos_bool)[0]
                            if len(pos_idx) == 0 or len(norm_idx) == 0:
                                continue
                            idx = np.concatenate([pos_idx, norm_idx])
                            im_y = np.concatenate([np.ones(len(pos_idx)), np.zeros(len(norm_idx))])
                            im_auc = fast_auroc(img[idx], im_y)
                            pix_auc = float("nan") if gt is None else fast_auroc(maps[idx].ravel(), gt[idx].ravel())
                            per_seed_acc.setdefault(gname, []).append({
                                "seed": seed, "category": cat,
                                "image_auroc": float(im_auc), "pixel_auroc": float(pix_auc),
                                "n_pos_images": int(len(pos_idx)),
                            })

                for gname, recs in per_seed_acc.items():
                    # macro over categories, then mean over seeds
                    per_seed = {}
                    for rec in recs:
                        per_seed.setdefault(rec["seed"], []).append(rec)
                    im_vals, pix_vals = [], []
                    for seed, rs in per_seed.items():
                        im_vals.append(float(np.nanmean([r["image_auroc"] for r in rs])))
                        pix_vals.append(float(np.nanmean([r["pixel_auroc"] for r in rs])))
                    n_pos = sum({r["category"]: r["n_pos_images"] for r in recs}.values())
                    pix_final = float(np.mean(pix_vals)) if pix_vals else float("nan")
                    reused = reuse_pixel.get((ds, method, shot, gname))
                    if reused is not None:
                        pix_final = reused
                    rows.append({
                        "dataset": ds, "method": method, "shot": shot, "group": gname,
                        "n_seeds": len(im_vals), "n_test_categories": len({r["category"] for r in recs}),
                        "n_pos_images": int(n_pos),
                        "image_auroc": float(np.mean(im_vals)) if im_vals else float("nan"),
                        "pixel_auroc": pix_final,
                    })
            print(f"[done] {ds} {method}", flush=True)

    out_csv = common.TABLES_DIR / "defect_breakdown.csv"
    common.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # markdown: per dataset / group, ours vs patchcore at k=1 and k=8
    md = ["# Defect-type / defect-size breakdown", ""]
    md.append("Offline recomputation from saved per-run scores; groups: defect size by mask area "
              "fraction (positives = defect images in bucket, negatives = all normal images of the "
              "same category; macro over categories, mean over seeds 42/0/1), and MVTec texture vs object.")
    md.append("")
    key_view = [(ds, g) for ds in args.datasets for g in
                (["size:small (<1%)", "size:medium (1-5%)", "size:large (>5%)"]
                 + (["category:texture", "category:object"] if ds == "mvtec-ad" else []))]
    by_key = {}
    for r in rows:
        by_key[(r["dataset"], r["group"], r["method"], r["shot"])] = r
    for ds in args.datasets:
        md.append(f"## {ds}")
        md.append("")
        md.append("| group | n pos imgs (k=1) | shot | ours img | ours pix | patchcore img | patchcore pix | Δpix (ours-P) |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for g in [grp for (d, grp) in key_view if d == ds]:
            for shot in args.shots:
                o = by_key.get((ds, g, "ours", shot))
                p = by_key.get((ds, g, "patchcore", shot))
                if not o and not p:
                    continue
                dp = (o["pixel_auroc"] - p["pixel_auroc"]) if (o and p) else float("nan")
                md.append(
                    f"| {g} | {o['n_pos_images'] if o else (p['n_pos_images'] if p else 0)} | {shot} | "
                    f"{o['image_auroc'] if o else float('nan'):.4f} | {o['pixel_auroc'] if o else float('nan'):.4f} | "
                    f"{p['image_auroc'] if p else float('nan'):.4f} | {p['pixel_auroc'] if p else float('nan'):.4f} | "
                    f"{dp:+.4f} |")
        md.append("")
    out_md = common.TABLES_DIR / "defect_breakdown.md"
    out_json = common.TABLES_DIR / "defect_breakdown.json"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    out_json.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print("\n".join(md))
    print(f"[saved] {out_md}, {out_csv}, {out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
