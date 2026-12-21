"""Compute anomaly-detection metrics from saved scores -> results/metrics/<id>.json.

Examples:
  python scripts/evaluate.py --run-id mvtec-ad__ours__k1__s042
  python scripts/evaluate.py --all
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402
import stats  # noqa: E402
from src.metrics import evaluate_category  # noqa: E402

METRIC_KEYS = ["image_auroc", "pixel_auroc", "pixel_ap", "pixel_auprom"]


def _load_mask(path: Path, size: tuple[int, int]) -> np.ndarray:
    resample = getattr(Image, "Resampling", Image).NEAREST
    with Image.open(path) as im:
        mask = im.convert("L").resize(size, resample)
        return (np.asarray(mask) > 0).astype(np.uint8)


def evaluate_run(run_id: str, allow_partial: bool = False) -> dict:
    run = common.find_run(run_id)
    split = common.load_split(run["dataset"])
    eval_cfg = common.load_eval_cfg()
    data_root = common.dataset_root(run["dataset"])
    run_dir = common.RUNS_DIR / run_id
    prom_cfg = eval_cfg.get("auprom", {})
    max_fpr = float(prom_cfg.get("max_fpr", 0.3))
    num_thr = int(prom_cfg.get("num_thresholds", 50))

    per_category: dict[str, dict] = {}
    for cat, info in split["categories"].items():
        npz_path = run_dir / "scores" / f"{cat}.npz"
        if not npz_path.exists():
            if allow_partial:
                print(f"[warn] {run_id}: missing scores for {cat}; skipped (partial)")
                continue
            raise FileNotFoundError(f"missing scores: {npz_path} (run scripts/run.py --run-id {run_id} first)")
        with np.load(npz_path, allow_pickle=False) as data:
            image_scores = data["image_scores"].astype(np.float64)
            anomaly_maps = data["anomaly_maps"].astype(np.float32)
            labels = data["labels"].astype(np.int64)
            masks_rel = [str(x) for x in data["masks"].tolist()]
            files = [str(x) for x in data["files"].tolist()]
        entries = info["test"]
        if len(entries) != labels.shape[0] or files != [e["file"] for e in entries]:
            raise ValueError(
                f"{run_id}/{cat}: saved scores do not match the frozen test manifest "
                "(rerun run.py after re-preparing data)"
            )
        expected_labels = np.asarray([int(e["label"]) for e in entries], dtype=np.int64)
        if not np.array_equal(labels, expected_labels):
            raise ValueError(f"{run_id}/{cat}: saved labels disagree with frozen manifest")

        height, width = anomaly_maps.shape[1], anomaly_maps.shape[2]
        gt = np.zeros((len(entries), height, width), dtype=np.uint8)
        for i, mask_rel in enumerate(masks_rel):
            if mask_rel:
                gt[i] = _load_mask(data_root / mask_rel, (width, height))

        per_category[cat] = evaluate_category(
            image_scores, labels, anomaly_maps, gt,
            max_fpr=max_fpr, num_thresholds=num_thr, with_prom=True,
        )

    if not per_category:
        raise SystemExit(f"{run_id}: no categories evaluated")

    summary: dict[str, dict] = {}
    for key in METRIC_KEYS:
        values = [v[key] for v in per_category.values() if v.get(key) is not None]
        if values:
            summary[key] = {"mean": stats.mean(values), "std": stats.stdev(values), "n": len(values)}
        else:
            summary[key] = {"mean": None, "std": None, "n": 0}

    record = {
        "id": run_id,
        "dataset": run["dataset"],
        "method": run["method"],
        "shot": int(run["shot"]),
        "seed": int(run["seed"]),
        "categories": len(per_category),
        "per_category": per_category,
        "summary": summary,
        "eval_cfg_sha256": common.sha256_file(common.EVAL_PATH),
    }
    common.write_json(common.METRICS_DIR / f"{run_id}.json", record)
    return record


def _fmt_metrics(record: dict) -> str:
    parts = []
    for key in METRIC_KEYS:
        item = record["summary"][key]
        if item["mean"] is None:
            parts.append(f"{key}=n/a")
        else:
            parts.append(f"{key}={item['mean']:.4f}±{item['std']:.4f}")
    return "  ".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate saved Paper 3 scores")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run-id", help="evaluate one run")
    group.add_argument("--all", action="store_true", help="evaluate every run that has saved scores")
    parser.add_argument("--force", action="store_true", help="recompute even if metrics JSON exists")
    parser.add_argument("--allow-partial", action="store_true", help="smoke mode: skip categories without scores")
    args = parser.parse_args()

    if args.run_id:
        record = evaluate_run(args.run_id, allow_partial=args.allow_partial)
        print(f"[ok] {record['id']}  categories={record['categories']}  {_fmt_metrics(record)}")
        return 0

    manifest = common.load_manifest()
    done = 0
    missing = 0
    for run in manifest["runs"]:
        metrics_path = common.METRICS_DIR / f"{run['id']}.json"
        if metrics_path.exists() and not args.force:
            done += 1
            continue
        score_dir = common.RUNS_DIR / run["id"] / "scores"
        if not score_dir.is_dir() or not any(score_dir.glob("*.npz")):
            missing += 1
            continue
        try:
            record = evaluate_run(run["id"], allow_partial=args.allow_partial)
        except Exception as exc:
            print(f"[fail] {run['id']}: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        print(f"[ok] {record['id']}  categories={record['categories']}  {_fmt_metrics(record)}")
        done += 1
    print(f"[summary] evaluated/present={done}  without_scores={missing}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
