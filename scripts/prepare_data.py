"""Scan a downloaded anomaly-detection dataset and freeze its split manifest.

The manifest (splits/<dataset>.json) records, per category, the sorted list of
normal training images (pool from which few-shot shots are sampled) and the
sorted test entries with binary labels and mask paths. It contains relative
paths only, so it is portable and can be committed (`splits/<dataset>.json`).

Datasets are NOT downloaded automatically (both require accepting licenses):
  MVTec AD: https://www.mvtec.com/company/research/datasets/mvtec-ad
  VisA:     https://github.com/amazon-science/spot-diff

Expected layouts
----------------
<PAPER3_DATA_ROOT>/mvtec_anomaly_detection/<category>/
    train/good/*.png
    test/{good,<defect>}/*.png
    ground_truth/<defect>/<stem>_mask.png
<PAPER3_DATA_ROOT>/VisA/
    split_csv/1cls.csv   (columns: object,split,label,image,mask)
    <object>/Data/Images/{Normal,Anomaly}/...
    <object>/Data/Masks/Anomaly/...

Usage:
  python scripts/prepare_data.py --dataset all
  python scripts/prepare_data.py --dataset mvtec-ad --check
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import common  # noqa: E402

GENERATOR = "scripts/prepare_data.py v1"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def _rel(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _summarize(manifest: dict) -> str:
    lines = [f"{manifest['dataset']}: {len(manifest['categories'])} categories"]
    for cat, info in manifest["categories"].items():
        entries = info["test"]
        n_norm = sum(1 for e in entries if e["label"] == 0)
        n_anom = sum(1 for e in entries if e["label"] == 1)
        lines.append(
            f"  {cat:14s} train_normal={len(info['train_normal']):4d} "
            f"test={len(entries):4d} (normal={n_norm:4d}, anomaly={n_anom:4d})"
        )
    return "\n".join(lines)


def build_mvtec(root: Path, categories: list[str]) -> dict:
    if not root.is_dir():
        raise SystemExit(f"MVTec AD root not found: {root}")
    out: dict[str, dict] = {}
    for cat in categories:
        cdir = root / cat
        if not cdir.is_dir():
            raise SystemExit(f"MVTec AD: missing category directory {cdir}")
        train_files = _images(cdir / "train" / "good")
        if not train_files:
            raise SystemExit(f"MVTec AD: no train/good images under {cdir}")
        test_dir = cdir / "test"
        test_dirs = sorted(d for d in test_dir.iterdir() if d.is_dir()) if test_dir.is_dir() else []
        if not test_dirs:
            raise SystemExit(f"MVTec AD: no test/* subdirectories under {cdir}")

        entries: list[dict] = []
        for defect_dir in test_dirs:
            defect = defect_dir.name
            label = 0 if defect == "good" else 1
            for img in _images(defect_dir):
                mask_rel = None
                if label == 1:
                    mask_path = cdir / "ground_truth" / defect / f"{img.stem}_mask.png"
                    if not mask_path.exists():
                        raise SystemExit(f"MVTec AD: missing mask for {img} -> {mask_path}")
                    mask_rel = _rel(mask_path, root)
                entries.append({
                    "file": _rel(img, root),
                    "mask": mask_rel,
                    "label": label,
                    "defect": defect,
                })
        entries.sort(key=lambda e: e["file"])
        out[cat] = {"train_normal": [_rel(p, root) for p in train_files], "test": entries}

    manifest = {
        "dataset": "mvtec-ad",
        "generator": GENERATOR,
        "root_rel": "mvtec_anomaly_detection",
        "categories": out,
    }
    return manifest


def build_visa(root: Path) -> dict:
    csv_path = root / "split_csv" / "1cls.csv"
    if not csv_path.is_file():
        raise SystemExit(
            f"VisA: missing {csv_path}. Download VisA (see configs/data/visa.yaml) "
            "and place <root>/VisA/split_csv/1cls.csv"
        )
    buckets: dict[str, dict[str, list[dict]]] = {}
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        required = {"object", "split", "label", "image", "mask"}
        if not required.issubset(fields):
            raise SystemExit(f"VisA: 1cls.csv must contain {sorted(required)}, got {sorted(fields)}")
        for row in reader:
            cat = (row["object"] or "").strip()
            split = (row["split"] or "").strip().lower()
            label_str = (row["label"] or "").strip().lower()
            image_rel = (row["image"] or "").strip().lstrip("./")
            mask_rel = (row["mask"] or "").strip().lstrip("./")
            if not cat or not image_rel:
                continue
            if split not in {"train", "test"}:
                continue
            img_path = root / image_rel
            if not img_path.is_file():
                raise SystemExit(f"VisA: image listed in 1cls.csv not found: {img_path}")
            bucket = buckets.setdefault(cat, {"train_normal": [], "test": []})
            if split == "train":
                if label_str != "normal":
                    raise SystemExit(f"VisA: non-normal image in train split: {image_rel}")
                bucket["train_normal"].append({"file": image_rel})
                continue
            if label_str == "normal":
                bucket["test"].append({"file": image_rel, "mask": None, "label": 0, "defect": "good"})
            elif label_str == "anomaly":
                if not mask_rel:
                    raise SystemExit(f"VisA: anomaly test image has no mask in 1cls.csv: {image_rel}")
                mask_path = root / mask_rel
                if not mask_path.is_file():
                    raise SystemExit(f"VisA: mask not found: {mask_path}")
                bucket["test"].append({"file": image_rel, "mask": mask_rel, "label": 1, "defect": "anomaly"})
            else:
                raise SystemExit(f"VisA: unknown label {label_str!r} for {image_rel}")

    out: dict[str, dict] = {}
    for cat in sorted(buckets):
        train_files = sorted(row["file"] for row in buckets[cat]["train_normal"])
        test_entries = sorted(buckets[cat]["test"], key=lambda e: e["file"])
        if not train_files:
            raise SystemExit(f"VisA: category {cat} has no normal training images")
        if not any(e["label"] == 1 for e in test_entries):
            raise SystemExit(f"VisA: category {cat} has no anomaly test images")
        out[cat] = {"train_normal": train_files, "test": test_entries}

    if not out:
        raise SystemExit("VisA: no categories parsed from split_csv/1cls.csv")
    manifest = {
        "dataset": "visa",
        "generator": GENERATOR,
        "root_rel": "VisA",
        "categories": out,
    }
    return manifest


def build_for(dataset: str, root: Path) -> dict:
    if dataset == "mvtec-ad":
        categories = common.dataset_config("mvtec-ad")["categories"]
        return build_mvtec(root, list(categories))
    if dataset == "visa":
        return build_visa(root)
    raise SystemExit(f"unknown dataset: {dataset}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Freeze dataset split manifests under splits/")
    parser.add_argument("--dataset", choices=["mvtec-ad", "visa", "all"], default="all")
    parser.add_argument("--root", default=None, help="dataset root (default: PAPER3_DATA_ROOT/<root_rel>)")
    parser.add_argument("--check", action="store_true", help="compare fresh scan with splits/<dataset>.json")
    args = parser.parse_args()

    datasets = ["mvtec-ad", "visa"] if args.dataset == "all" else [args.dataset]
    for dataset in datasets:
        root = Path(args.root).expanduser().resolve() if args.root else common.dataset_root(dataset)
        fresh = build_for(dataset, root)
        out_path = common.SPLITS_DIR / f"{dataset}.json"
        if args.check:
            if not out_path.exists():
                print(f"[check] {common.rel(out_path)} does not exist")
                return 1
            on_disk = common.read_json(out_path)
            if on_disk != fresh:
                print(f"[check] {common.rel(out_path)} differs from a fresh scan; rerun prepare_data.py")
                return 1
            print(f"[check] {dataset}: manifest matches a fresh scan")
            print(_summarize(on_disk))
            continue
        common.write_json(out_path, fresh)
        print(_summarize(fresh))
        print(f"[saved] {common.rel(out_path)}  sha256={common.sha256_file(out_path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
