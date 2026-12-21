"""Generate configs/runs.yaml (the run manifest) and configs/runs.csv.

python scripts/gen_matrix.py            # write manifest + csv
python scripts/gen_matrix.py --check    # validate the manifest on disk

Runs are (dataset x method x shot x seed); the per-method shot/seed grid comes
from configs/methods.yaml, so a method is only expanded on settings it supports.
The manifest is deterministic (no timestamps) and records the sha256 of every
design file it was generated from.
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

GENERATOR = "scripts/gen_matrix.py v1"


def build(matrix: dict, methods: dict) -> dict:
    datasets = list(matrix["datasets"])
    runs: list[dict] = []
    seen: set[str] = set()
    for dataset in datasets:
        for method_name, spec in methods.items():
            shots = [int(s) for s in spec["shots"]]
            seeds = [int(s) for s in spec["seeds"]]
            for shot in shots:
                for seed in seeds:
                    run_id = common.make_run_id(dataset, method_name, shot, seed)
                    if run_id in seen:
                        raise SystemExit(f"duplicate run id: {run_id}")
                    seen.add(run_id)
                    runs.append({
                        "id": run_id,
                        "dataset": dataset,
                        "method": method_name,
                        "shot": shot,
                        "seed": seed,
                        "data": common.rel(common.DATA_CONFIGS / f"{dataset}.yaml"),
                        "train": common.rel(common.TRAIN_PATH),
                        "eval": common.rel(common.EVAL_PATH),
                    })

    # Deterministic pairing-friendly order: dataset -> shot -> seed -> method.
    # Same-shot/same-seed runs of different methods land next to each other.
    runs.sort(key=lambda r: (datasets.index(r["dataset"]), r["shot"], r["seed"], list(methods).index(r["method"])))

    expected = int(matrix["expected_runs"])
    if len(runs) != expected:
        raise SystemExit(f"matrix produces {len(runs)} runs, expected_runs says {expected}")

    counts: dict[str, dict[str, int]] = {
        "by_dataset": {}, "by_method": {}, "by_shot": {}, "by_seed": {},
    }
    for run in runs:
        for key, bucket in (
            ("dataset", "by_dataset"), ("method", "by_method"),
            ("shot", "by_shot"), ("seed", "by_seed"),
        ):
            value = str(run[key])
            counts[bucket][value] = counts[bucket].get(value, 0) + 1

    manifest = {
        "meta": {
            "description": "Paper 3 run matrix: datasets x methods x shots x seeds",
            "generator": GENERATOR,
            "expected_runs": expected,
            "run_count": len(runs),
            "datasets": datasets,
            "methods": list(methods),
            "counts": counts,
            "matrix_sha256": common.sha256_file(common.MATRIX_PATH),
            "methods_sha256": common.sha256_file(common.METHODS_PATH),
            "train_sha256": common.sha256_file(common.TRAIN_PATH),
            "eval_sha256": common.sha256_file(common.EVAL_PATH),
            "git_commit": common.git_commit(),
        },
        "runs": runs,
    }
    return manifest


def write_csv(manifest: dict, path: Path) -> None:
    fields = ["id", "dataset", "method", "shot", "seed", "data", "train", "eval"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for run in manifest["runs"]:
            writer.writerow({key: run[key] for key in fields})


def summary(manifest: dict) -> str:
    lines = [f"runs: {manifest['meta']['run_count']}"]
    for bucket, values in manifest["meta"]["counts"].items():
        lines.append(f"  {bucket:12s} " + "  ".join(f"{k}={v}" for k, v in values.items()))
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate the Paper 3 run manifest")
    parser.add_argument("--check", action="store_true", help="validate the on-disk manifest instead of writing")
    args = parser.parse_args()

    matrix = common.load_matrix()
    methods = common.load_methods()
    fresh = build(matrix, methods)

    if args.check:
        on_disk = common.load_manifest()
        for key in ("matrix_sha256", "methods_sha256", "train_sha256", "eval_sha256"):
            if on_disk["meta"].get(key) != fresh["meta"][key]:
                print(f"[check] {key} changed since runs.yaml was generated; rerun gen_matrix.py")
                return 1
        if on_disk["meta"]["run_count"] != fresh["meta"]["run_count"]:
            print("[check] run count mismatch")
            return 1
        print("[check] manifest is up to date")
        print(summary(on_disk))
        return 0

    header = (
        "# Paper 3 run manifest -- GENERATED FILE, do not edit by hand.\n"
        "# Regenerate with: python scripts/gen_matrix.py\n"
        "# Design: datasets x methods (from configs/methods.yaml) x shots x seeds.\n"
        "# Run ids: <dataset>__<method>__k<shot>__s<seed>."
    )
    common.write_yaml(common.MANIFEST_PATH, fresh, header=header)
    write_csv(fresh, common.RUNS_CSV_PATH)
    print(summary(fresh))
    print(f"[saved] {common.rel(common.MANIFEST_PATH)}")
    print(f"[saved] {common.rel(common.RUNS_CSV_PATH)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
