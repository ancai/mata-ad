"""Recompute the per-image scores of the `ours` (MATA) runs with the
non-transductive `fixed_sigmoid` image score and refresh the saved score files.

The pixel anomaly maps are NOT touched (they remain the batch min-max fused
maps stored by `scripts/run.py`); only `image_scores` in
`results/runs/<run_id>/scores/<category>.npz` is replaced by

    alpha * sigmoid((g - g_c)/g_s)
      + (1 - alpha) * sigmoid((max(raw fused map) - l_c)/l_s)

with the fixed constants from `configs/train.yaml` (`ours.image_fixed_sigmoid`).
Everything is recomputed offline from `exp_cache` (CLIP `g` + dense maps,
DINOv2 test tokens) and the few-shot DINOv2 memory banks built exactly as in
`OurMethod.fit`; no image encoder forward on the full test set is needed.

Before replacing a score file, the old `image_scores` are copied to
`results/img_scores_backup_batch_minmax/<run_id>/<category>.npy` (only once).

Usage:
  python scripts/_recompute_img_scores.py [--datasets mvtec-ad visa]
      [--shots 1,2,4,8] [--seeds 42,0,1] [--dry-run] [--device cuda:0]
"""
from __future__ import annotations

import argparse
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
    CACHE,
    SIZE,
    W_MAP,
    _mm_batch,
    _mm_1d,
    _sigmoid_1d,
    fast_auroc,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["mvtec-ad", "visa"])
    ap.add_argument("--shots", default="1,2,4,8")
    ap.add_argument("--seeds", default="42,0,1")
    ap.add_argument("--dry-run", action="store_true", help="compute and check only; do not write")
    ap.add_argument("--device", default=os.environ.get("PAPER3_DEVICE", "cuda:0"))
    ap.add_argument("--backup-dir", default=str(ROOT / "results" / "img_scores_backup_batch_minmax"))
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from PIL import Image
    from torchvision import transforms

    from src.methods import make_method

    shots = [int(s) for s in args.shots.split(",") if s.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    assert all(s > 0 for s in shots)
    device = args.device if torch.cuda.is_available() or not args.device.startswith("cuda") else "cpu"
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print(f"[warn] cuda requested ({args.device}) but not available; falling back to cpu", flush=True)

    train_cfg = common.load_train_cfg()
    method_cfg = common.load_methods()["ours"]
    ours_cfg = train_cfg.get("ours", {})
    assert str(ours_cfg.get("image_score_mode", "")).lower() == "fixed_sigmoid", \
        "configs/train.yaml must set ours.image_score_mode: fixed_sigmoid"
    cal = ours_cfg["image_fixed_sigmoid"]
    alpha = float(cal["alpha"])
    assert str(ours_cfg.get("image_score", "max")).lower() == "max", \
        "this script scores the raw fused-map max (image_score: max)"

    method = make_method("ours", category="dummy", shot=max(seeds[0], 1), seed=seeds[0],
                         device=device, train_cfg=train_cfg, method_cfg=method_cfg)
    dino_model, dev = method._ensure_dino()
    dino_model.eval()
    method.model = None

    img_size = int(train_cfg.get("image_size", 448))
    dino_size = max(14, (img_size // 14) * 14)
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

    audit_path = common.TABLES_DIR / "norm_raw_img.json"
    audit_ref = None
    if audit_path.exists():
        import json

        audit_ref = json.loads(audit_path.read_text(encoding="utf-8"))["per_seed"]

    t_start = time.time()
    n_written = 0
    for ds in args.datasets:
        split = common.load_split(ds)
        data_root = common.dataset_root(ds)
        for shot in shots:
            for seed in seeds:
                run_id = common.make_run_id(ds, "ours", shot, seed)
                run = common.find_run(run_id)
                sdir = common.RUNS_DIR / run_id / "scores"
                old_vals, new_vals, recon_vals = [], [], []
                for cat, info in split["categories"].items():
                    entries = info["test"]
                    labels = np.asarray([int(e["label"]) for e in entries], dtype=np.int64)
                    n = len(entries)
                    npz_path = sdir / f"{cat}.npz"
                    with np.load(npz_path, allow_pickle=False) as z:
                        arrays = {k: z[k] for k in z.files}
                    if not np.array_equal(arrays["labels"].astype(np.int64), labels):
                        raise ValueError(f"{run_id}/{cat}: labels mismatch")
                    if [str(x) for x in arrays["files"].tolist()] != [e["file"] for e in entries]:
                        raise ValueError(f"{run_id}/{cat}: file order mismatch")

                    cpath = CACHE / f"{ds}_{cat}_clip.npz"
                    dpath = CACHE / f"{ds}_{cat}_dino_test.npy"
                    if not cpath.exists() or not dpath.exists():
                        raise FileNotFoundError(f"missing cache for {ds}/{cat}")
                    zc = np.load(cpath)
                    g = zc["g"].astype(np.float64)
                    cm = zc["cm"].astype(np.float32)
                    dt_np = np.load(dpath).astype(np.float32)
                    b, npatch, c_dim = dt_np.shape
                    side = int(round(npatch ** 0.5))
                    assert side * side == npatch
                    dt_n = F.normalize(torch.from_numpy(dt_np).reshape(-1, c_dim).to(dev), dim=-1)
                    cm_t = torch.from_numpy(cm).to(dev)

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
                        fused_raw = W_MAP * cm_t + (1.0 - W_MAP) * dm_raw
                        loc_raw = fused_raw.reshape(b, -1).max(dim=1).values.double().cpu().numpy()
                        # old (batch min-max) score reconstructed from the same cache
                        T_map = W_MAP * _mm_batch(cm_t) + (1.0 - W_MAP) * _mm_batch(dm_raw)
                        loc_old = T_map.reshape(b, -1).max(dim=1).values.double().cpu().numpy()

                    g_n = _sigmoid_1d(g, cal["g_center"], cal["g_scale"])
                    l_n = _sigmoid_1d(loc_raw, cal["local_center"], cal["local_scale"])
                    new_scores = (alpha * g_n + (1.0 - alpha) * l_n).astype(np.float32)
                    old_scores = arrays["image_scores"].astype(np.float64)
                    recon = 0.40 * _mm_1d(g) + 0.60 * _mm_1d(loc_old)

                    old_vals.append(fast_auroc(old_scores, labels))
                    new_vals.append(fast_auroc(new_scores, labels))
                    recon_vals.append(fast_auroc(recon, labels))

                    if not args.dry_run:
                        bdir = Path(args.backup_dir) / run_id
                        bdir.mkdir(parents=True, exist_ok=True)
                        bfile = bdir / f"{cat}.npy"
                        if not bfile.exists():
                            np.save(bfile, arrays["image_scores"])
                        new_arrays = dict(arrays)
                        new_arrays["image_scores"] = new_scores
                        tmp = npz_path.with_suffix(".tmp.npz")
                        np.savez_compressed(tmp, **new_arrays)
                        os.replace(tmp, npz_path)
                        n_written += 1
                    del dt_n, cm_t, fused_raw, T_map

                ref = None
                if audit_ref is not None:
                    try:
                        ref = audit_ref[ds][str(shot)]["raw_fused_max_fixed_af"][str(seed)]
                    except Exception:
                        ref = None
                msg = (f"[{run_id}] img AUROC macro: old_saved={np.mean(old_vals):.6f} "
                       f"old_recon={np.mean(recon_vals):.6f} new={np.mean(new_vals):.6f}")
                if ref is not None:
                    msg += f" audit_ref={ref:.6f} (|new-ref|={abs(np.mean(new_vals) - ref):.2e})"
                print(msg, flush=True)

    print(f"[done] {'dry-run' if args.dry_run else 'wrote'} {n_written} score files "
          f"in {time.time() - t_start:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
