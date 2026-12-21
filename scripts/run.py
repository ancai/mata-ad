"""Run one matrix entry: adapt a method on `shot` normal images per category and
save per-category scores + anomaly maps under results/runs/<run_id>/scores/.

Example:
  python scripts/run.py --run-id mvtec-ad__ours__k1__s042
  python scripts/run.py --run-id mvtec-ad__ours__k1__s042 --limit-categories 1 --force
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402
from src.methods import make_method  # noqa: E402


def _scores_complete(run_id: str, categories: list[str]) -> bool:
    run_dir = common.RUNS_DIR / run_id
    if not (run_dir / "meta.json").exists():
        return False
    score_dir = run_dir / "scores"
    return all((score_dir / f"{cat}.npz").exists() for cat in categories)


def _save_scores(run_dir: Path, category: str, pred: dict, test_entries: list[dict]) -> None:
    if not isinstance(pred, dict) or "image_scores" not in pred or "anomaly_maps" not in pred:
        raise ValueError("method.predict must return {'image_scores': ..., 'anomaly_maps': ...}")
    image_scores = np.asarray(pred["image_scores"], dtype=np.float32).reshape(-1)
    maps = np.asarray(pred["anomaly_maps"], dtype=np.float32)
    n = len(test_entries)
    if image_scores.shape[0] != n:
        raise ValueError(f"{category}: expected {n} image scores, got {image_scores.shape[0]}")
    if maps.ndim != 3 or maps.shape[0] != n:
        raise ValueError(f"{category}: anomaly_maps must be (N,H,W) with N={n}, got {maps.shape}")
    if not np.all(np.isfinite(image_scores)) or not np.all(np.isfinite(maps)):
        raise ValueError(f"{category}: non-finite scores/maps produced")
    labels = np.asarray([int(e["label"]) for e in test_entries], dtype=np.int8)
    masks = np.asarray([e.get("mask") or "" for e in test_entries], dtype=np.str_)
    files = np.asarray([e["file"] for e in test_entries], dtype=np.str_)
    out_dir = run_dir / "scores"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / f"{category}.npz",
        image_scores=image_scores,
        anomaly_maps=maps.astype(np.float16),
        labels=labels,
        masks=masks,
        files=files,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one Paper 3 matrix entry")
    parser.add_argument("--run-id", required=True, help="e.g. mvtec-ad__ours__k1__s042 (see configs/runs.yaml)")
    parser.add_argument("--device", default=common.default_device(), help="auto | cuda:0 | mps | cpu")
    parser.add_argument("--force", action="store_true", help="re-run even if complete")
    parser.add_argument("--limit-categories", type=int, default=0,
                        help="debug: only first K categories (0 = all). Note: evaluate.py --allow-partial for smoke runs")
    args = parser.parse_args()

    run = common.find_run(args.run_id)
    split = common.load_split(run["dataset"])
    all_categories = list(split["categories"].keys())
    categories = all_categories[: args.limit_categories] if args.limit_categories else all_categories
    run_dir = common.RUNS_DIR / run["id"]

    if not args.force and _scores_complete(run["id"], categories):
        print(f"[skip] {run['id']} already has complete scores")
        return 0
    if run_dir.exists() and args.force:
        shutil.rmtree(run_dir)

    data_root = common.dataset_root(run["dataset"])
    if not data_root.is_dir():
        print(f"[error] dataset root not found: {data_root} (set PAPER3_DATA_ROOT)", file=sys.stderr)
        return 1

    train_cfg = common.load_train_cfg()
    method_cfg = common.load_methods().get(run["method"], {})
    methods_manifest = common.load_methods()
    if run["method"] not in methods_manifest:
        print(f"[error] method {run['method']!r} is not in configs/methods.yaml", file=sys.stderr)
        return 1

    started = time.time()
    selected: dict[str, list[str]] = {}
    for cat in categories:
        info = split["categories"][cat]
        try:
            files = common.select_shots(info["train_normal"], run["shot"], run["seed"], category=cat)
            selected[cat] = files
            t0 = time.time()
            method = make_method(
                run["method"],
                category=cat,
                shot=run["shot"],
                seed=run["seed"],
                device=args.device,
                train_cfg=train_cfg,
                method_cfg=method_cfg,
            )
            if run["shot"] > 0 and getattr(method, "requires_fit", True):
                method.fit(files, data_root)
            pred = method.predict(info["test"], data_root)
            _save_scores(run_dir, cat, pred, info["test"])
            print(f"[ok] {run['id']} / {cat}: {len(info['test'])} test images ({time.time() - t0:.1f}s)")
        except Exception as exc:  # fail fast with context
            print(f"[fail] {run['id']} / {cat}: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1

    meta = {
        "run": run,
        "device": args.device,
        "scored_categories": categories,
        "selected_normal": selected,
        "train_cfg_sha256": common.sha256_file(common.TRAIN_PATH),
        "eval_cfg_sha256": common.sha256_file(common.EVAL_PATH),
        "git_commit": common.git_commit(),
        "elapsed_seconds": round(time.time() - started, 2),
        "note": "scores stored at 256x256 per configs/train.yaml eval_size" if args.limit_categories == 0 else "partial smoke run",
    }
    common.write_json(run_dir / "meta.json", meta)
    print(f"[done] {run['id']} in {meta['elapsed_seconds']}s -> {common.rel(run_dir)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
