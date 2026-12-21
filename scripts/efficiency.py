"""Efficiency table: run wall-clock per (dataset, method, shot) from
`results/runs/<id>/meta.json`, optional backbone parameter counts.

Usage:
  python scripts/efficiency.py [--params]
Outputs:
  results/tables/efficiency.md (+ efficiency.csv)
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402


def _run_meta(run_id: str) -> dict | None:
    p = common.RUNS_DIR / run_id / "meta.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _test_counts(dataset: str) -> dict[str, int]:
    split = common.load_split(dataset)
    return {cat: len(info["test"]) for cat, info in split["categories"].items()}


def collect_timings(manifest: dict) -> list[dict]:
    datasets = sorted({r["dataset"] for r in manifest["runs"]})
    counts = {ds: _test_counts(ds) for ds in datasets}
    rows: list[dict] = []
    groups: dict[tuple, list[float]] = defaultdict(list)
    for r in manifest["runs"]:
        meta = _run_meta(r["id"])
        if meta is None:
            continue
        elapsed = meta.get("elapsed_seconds")
        if elapsed is None:
            continue
        n_img = sum(counts[r["dataset"]].values())
        groups[(r["dataset"], r["method"], int(r["shot"]))].append(float(elapsed))
        rows.append({
            "run_id": r["id"], "dataset": r["dataset"], "method": r["method"],
            "shot": int(r["shot"]), "seed": int(r["seed"]),
            "elapsed_seconds": float(elapsed), "n_test_images": n_img,
            "ms_per_image": 1000.0 * float(elapsed) / max(n_img, 1),
        })
    return rows, groups, counts


def _params() -> list[tuple[str, str, float]]:
    from src import backbones

    clip = common.load_train_cfg()
    ours_hp = clip.get("ours", {})
    methods = common.load_methods()
    winclip_hp = clip.get("winclip", {})

    def count(model) -> float:
        return sum(p.numel() for p in model.parameters()) / 1e6

    out = []
    try:
        clip_m, _, _, _ = backbones.load_clip(ours_hp.get("clip_model", "ViT-B-16"),
                                              ours_hp.get("clip_pretrained", "laion2b_s34b_b88k"),
                                              "cpu")
        dino_m, _ = backbones.load_dinov2(ours_hp.get("dino_hub", "dinov2_vits14"), "cpu")
        out.append(("ours", "CLIP " + ours_hp.get("clip_model", "ViT-B-16"), count(clip_m)))
        out.append(("ours", "DINOv2 " + ours_hp.get("dino_hub", "dinov2_vits14"), count(dino_m)))
        patch_hp = clip.get("patchcore", {})
        out.append(("patchcore", "DINOv2 " + patch_hp.get("dino_hub", "dinov2_vits14"), count(dino_m)))
    except Exception as exc:  # pragma: no cover - optional
        print(f"[warn] ours param load failed: {type(exc).__name__}: {exc}", file=sys.stderr)
    try:
        wc_m, _, _, _ = backbones.load_clip(winclip_hp.get("clip_model", "ViT-B-16-plus-240"),
                                            winclip_hp.get("clip_pretrained", "laion400m_e31"),
                                            "cpu")
        out.append(("winclip", "CLIP " + winclip_hp.get("clip_model", "ViT-B-16-plus-240"), count(wc_m)))
    except Exception as exc:  # pragma: no cover - optional
        print(f"[warn] winclip param load failed: {type(exc).__name__}: {exc}", file=sys.stderr)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", action="store_true", help="load backbones and count parameters (needs torch/weights)")
    args = ap.parse_args()

    manifest = common.load_manifest()
    rows, groups, counts = collect_timings(manifest)
    common.TABLES_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = common.TABLES_DIR / "efficiency.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    md = ["# Efficiency", ""]
    md.append("Wall-clock per full-dataset run (fit + predict + save scores) from `results/runs/*/meta.json`; "
              "`ms/img` divides by the dataset's test image count.")
    md.append("")
    md.append("| dataset | method | shot | n runs | mean s | sd s | min s | ms/img |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for (ds, method, shot) in sorted(groups, key=lambda k: (k[0], {"ours": 0, "winclip": 1, "patchcore": 2}.get(k[1], 9), k[2])):
        vals = groups[(ds, method, shot)]
        n_img = sum(counts[ds].values())
        md.append(f"| {ds} | {method} | {shot} | {len(vals)} | {st.mean(vals):.1f} | "
                  f"{st.pstdev(vals) if len(vals) > 1 else 0.0:.1f} | {min(vals):.1f} | "
                  f"{1000 * st.mean(vals) / max(n_img, 1):.1f} |")
    md.append("")

    if args.params:
        params = _params()
        md.append("## Frozen backbone parameters (M, inference only; no gradient training)")
        md.append("")
        md.append("| method | component | params (M) |")
        md.append("|---|---|---:|")
        totals: dict[str, float] = defaultdict(float)
        for method, comp, n in params:
            md.append(f"| {method} | {comp} | {n:.1f} |")
            totals[method] += n
        for method in ("ours", "winclip", "patchcore"):
            if totals.get(method):
                md.append(f"| {method} | **total** | **{totals[method]:.1f}** |")
        md.append("")

    out_md = common.TABLES_DIR / "efficiency.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"[saved] {out_md}, {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
